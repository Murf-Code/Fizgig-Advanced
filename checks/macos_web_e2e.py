"""Exercise Fizgig's local HTTP server and Mac launch planning without opening a browser."""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
PRESET_RANKS = {
    "anima": [16, 16, 16, 32], "sdxl": [16, 32], "anima_29b": [16, 16, 32],
    "zimage": [8, 16, 16], "zimage_base": [8, 16, 16], "flux3": [16, 16, 32],
    "qwen_image21": [8, 8, 16, 16], "moss_image": [16, 16, 32, 32],
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_server(proc, port, images, split):
    headers = {"Content-Type": "application/json"}

    def request(path, payload=None):
        conn = HTTPConnection(HOST, port, timeout=15)
        try:
            data = None if payload is None else json.dumps(payload)
            conn.request("GET" if data is None else "POST", path, data, headers)
            response = conn.getresponse()
            require(response.status == 200, f"{path} returned HTTP {response.status}")
            result = response.read()
            return json.loads(result) if path.startswith("/api/") else result
        finally:
            conn.close()

    deadline = time.monotonic() + 60
    while True:
        require(proc.poll() is None, "Fizgig exited during startup")
        try:
            page = request("/").decode()
            break
        except ConnectionRefusedError:
            require(time.monotonic() < deadline, "Timed out starting Fizgig")
            time.sleep(0.1)
    token = re.search(r'name="fizgig-token" content="([^"]+)"', page)
    require(token and "<title>Fizgig" in page, "Missing Fizgig page or session token")
    headers["X-Fizgig-Token"] = token.group(1)
    schema = request("/api/schema")
    require(schema["mps"] and schema["order"] == list(PRESET_RANKS), "Expected the Mac training models")
    models = request("/api/prefs")["models"]
    require(all(models[k] == str(path) for k, path in split.items()), "Local Anima split files not detected")
    # Plan commands only. Placeholder model files and a copy of the app icon suffice.
    (images / "icon.png").write_bytes(request("/icon-512.png"))
    (images / "icon.txt").write_text("Fizgig icon")
    studio = request("/api/studio/families")["families"]
    require([f["key"] for f in studio] == schema["order"], "Studio and training model lists differ")
    for family, ranks in PRESET_RANKS.items():
        desc = next(f for f in schema["families"] if f["key"] == family)
        paths = {}
        for file in desc["model_files"]:
            if file["required"] or file["role"] == "training_adapter":
                key = file["pref_key"]
                path = split.get(key, images.parent / f"{key}.safetensors")
                path.touch()
                paths[key] = str(path)
        request("/api/prefs", {"changes": paths})
        prefs = request("/api/prefs")["models"]
        require(all(prefs[k] == path for k, path in paths.items()), f"{family} failed to save model paths")
        by_role = {f["role"]: paths[f["pref_key"]] for f in desc["model_files"] if f["pref_key"] in paths}
        check_plan(request, family, desc["form"], ranks, images, by_role)
        layout = request(f"/api/studio/layout?family={family}")
        require(layout["key"] == family and layout["size"] == "512" and not layout["reference_kind"]
                and not layout["dit_fast"] and not layout["turbo_preview"], f"Unexpected {family} Studio settings")
    blocked = request("/api/plan", {"family": "krea2", "values": {}, "image_folder": str(images)})
    require(not blocked["stages"] and any("MPS" in p for p in blocked["problems"]), "Expected Krea 2 rejection")
    stats = request("/api/stats")
    require(stats["unified_memory"] and "MPS" in stats["device_name"] and stats["ram"][1] > 0
            and stats["vram"] == [0, 0], "Expected unified RAM in device stats")


def check_plan(request, family, form, ranks, images, paths):
    defaults = {r["key"]: r["default"] for s in form["sections"] for r in s["rows"]}
    presets = request(f"/api/presets?family={family}")["builtin"]
    require(presets == [p["name"] for p in form["presets"]] and len(presets) == len(ranks), f"{family} presets differ")
    for name, rank in zip(presets, ranks):
        values = request("/api/preset", {"family": family, "name": name, "values": defaults})["values"]
        require(int(values["NETWORK_DIM"]) == rank and values["OPTIMIZER_TYPE"] == "adamw"
                and values["BATCH_SIZE"] == "1", f"Wrong defaults for {name}")
        state = request("/api/form/state", {"family": family, "values": values})
        require(state["kind"] == "standard" and state["vram_plan"]["unavailable"], "Unexpected CUDA planner")

        payload = {"family": family, "values": values, "image_folder": str(images)}
        plan = request("/api/plan", payload)
        require(not plan["problems"] and plan["stages"], f"{family} plan failed: {plan['problems']}")
        command = plan["stages"][-1]["cmd"]
        expected = dict(paths, family=family, precision="bf16", optimizer_type="adamw", compile_blocks="off",
                        sample_width="512", sample_height="512", network_dim=str(rank))
        if family == "anima" and name == presets[0]:
            expected["max_train_epochs"] = "1"
            require(float(command[command.index("--network_alpha") + 1]) == 8, "Expected Anima Standard alpha 8")
        for key, value in expected.items():
            flag = "--" + key
            require(flag in command and command[command.index(flag) + 1] == value, f"Unexpected {family} {flag}")
        require(not {"--speed_lora", "--preview_checkpoint", "--preview_int8", "--look_lora", "--blocks_to_swap",
                     "--batch_size_auto", "--auto_recaption"} & set(command), f"Unexpected CUDA options for {family}")
        for stage, role in (("latents", "vae"), ("text", "text_encoder")):
            cache = next(s["cmd"] for s in plan["stages"] if stage in s["cmd"])
            require(cache[cache.index("--model") + 1] == paths.get(role, paths["dit"]),
                    f"Incorrect {family} cache file for {stage}")
    values["OPTIMIZER_TYPE"] = "adamw8bit"
    blocked = request("/api/plan", payload)
    require(not blocked["stages"] and any("AdamW" in issue for issue in blocked["problems"]),
            "Expected the Mac planner to reject the 8-bit optimizer")


def main():
    with tempfile.TemporaryDirectory(prefix="Fizgig HTTP ") as temp:
        profile = Path(temp)
        images = profile / "Test images"
        images.mkdir()
        models = profile / "Mac models"
        split = {"anima_dit": models / "diffusion_models/anima-base-v1.0.safetensors",
                 "anima_text_encoder": models / "text_encoders/qwen_3_06b_base.safetensors",
                 "anima_vae": models / "vae/qwen_image_vae.safetensors"}
        for path in split.values():
            path.parent.mkdir(parents=True)
            path.touch()
        prefs = {"update_check": "0", "lan_discovery": "0",
                 "lora_output_dir": str(profile / "exports"), "cache_dir": str(profile / "cache")}
        (profile / "prefs.json").write_text(json.dumps(prefs))
        env = {k: v for k, v in os.environ.items() if not k.startswith("FIZGIG_")}
        env.update(FIZGIG_USER_DATA=temp, HOME=temp, HF_HUB_OFFLINE="1", FIZGIG_ANIMA_MODELS=str(models))
        if sys.platform != "darwin":
            env["FIZGIG_GPU_BACKEND"] = "mps"
            print("Simulating Mac browser settings on", sys.platform, flush=True)
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
        command = [sys.executable, "-I", "-B", str(ROOT / "fizgig.py"), "--web", "--host", HOST, "--port", str(port)]
        with subprocess.Popen(command, cwd=ROOT, env=env) as proc:
            try:
                check_server(proc, port, images, split)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    print("HTTP checks passed for presets, model paths, planning, Studio, MPS restrictions and unified RAM.")
    print("Models checked:", ", ".join(PRESET_RANKS))
    print("Safari rendering and Metal execution require separate checks.")


if __name__ == "__main__":
    main()
