"""Local Windows-friendly launcher, intentionally separate from the live trainer."""
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog,messagebox,ttk

ROOT=Path(__file__).resolve().parents[1]


def main():
    root=tk.Tk()
    root.title("Fizgig — Latent Forge research qualification")
    root.minsize(720,550)
    root.columnconfigure(0,weight=1)
    root.rowconfigure(2,weight=1)
    panel=ttk.Frame(root,padding=12)
    panel.grid(sticky="nsew")
    panel.columnconfigure(1,weight=1)
    ttk.Label(panel,text="Full-size Krea 2 GPU qualification",font=("Segoe UI",13,"bold")).grid(row=0,columnspan=3,sticky="w")
    ttk.Label(panel,text="Close Fizgig and other GPU workloads before starting. Synthetic latent execution only.",wraplength=680).grid(row=1,columnspan=3,sticky="w",pady=(0,8))
    defaults=dict(raw="",archive="",precision="int8",swap=26,pixels=512,rank=4,alpha=4,block=24,cycles=1,seed=42,output="",resume="",vram_gib=10.0,directions=4,reuse=1)
    values={k:tk.StringVar(value=str(v)) for k,v in defaults.items()}
    def browse(key):
        p=(filedialog.askdirectory() if key=="output" else filedialog.askopenfilename(filetypes=[("Safetensors","*.safetensors"),("All files","*.*")]))
        if p: values[key].set(p)
    labels={"raw":"RAW base","archive":"Refined INT4 archive","output":"Output folder","resume":"Resume checkpoint"}
    for i,key in enumerate(("raw","archive","output","resume"),2):
        ttk.Label(panel,text=labels[key]).grid(row=i,column=0,sticky="w")
        ttk.Entry(panel,textvariable=values[key]).grid(row=i,column=1,sticky="ew",padx=5,pady=2)
        ttk.Button(panel,text="Browse…",command=lambda k=key:browse(k)).grid(row=i,column=2)
    for i,key in enumerate(("precision","swap","pixels","rank","alpha","block","cycles","seed","vram_gib","directions","reuse"),6):
        ttk.Label(panel,text=key.replace("_"," ").capitalize()).grid(row=i,column=0,sticky="w")
        if key == "precision":
            ttk.Combobox(panel,textvariable=values[key],state="readonly",values=("int8","refined_int4")).grid(row=i,column=1,sticky="ew",padx=5,pady=2)
        else:
            ttk.Entry(panel,textvariable=values[key]).grid(row=i,column=1,sticky="ew",padx=5,pady=2)
    buttons=ttk.Frame(root,padding=(12,0))
    buttons.grid(sticky="ew")
    log=tk.Text(root,height=14,wrap="word",state="disabled")
    log.grid(sticky="nsew",padx=12,pady=12)
    events=queue.Queue()
    running=False
    def write(s):
        log.configure(state="normal")
        log.insert("end",s+"\n")
        log.see("end")
        log.configure(state="disabled")
    def read_config():
        from run_latent_forge_full_gpu import validate_config
        c={k:v.get() for k,v in values.items()}
        for k in ("swap","pixels","rank","block","cycles","seed","directions","reuse"): c[k]=int(c[k])
        c["alpha"]=float(c["alpha"])
        c["vram_gib"]=float(c["vram_gib"]) if c["vram_gib"].strip() else None
        return validate_config(c)
    def load_config():
        p=filedialog.askopenfilename(filetypes=[("JSON configuration","*.json")])
        if not p:return
        try:
            from run_latent_forge_full_gpu import validate_config
            c=validate_config(json.loads(Path(p).read_text(encoding="utf-8-sig")))
            for k,v in c.items():values[k].set("" if v is None else str(v))
        except Exception as e:messagebox.showerror("Invalid configuration",str(e))
    def start():
        nonlocal running
        if running:return
        try:
            c=read_config()
            if not messagebox.askyesno("Exclusive GPU access","Have you closed Fizgig and all other GPU workloads? This is an experimental full-model test, not a production training run."):
                return
            output=Path(c["output"])
            output.mkdir(parents=True,exist_ok=True)
            import tempfile
            f=tempfile.NamedTemporaryFile(mode="w",suffix=".json",prefix="latent-forge-",dir=output,delete=False,encoding="utf-8")
            with f:json.dump(c,f,indent=2)
            path=Path(f.name)
        except Exception as e:
            messagebox.showerror("Cannot start",str(e));return
        running=True
        start_btn.configure(state="disabled")
        load_btn.configure(state="disabled")
        def worker():
            try:
                with (output/"qualification.log").open("a",encoding="utf-8") as evidence:
                    with subprocess.Popen([sys.executable,"-u",str(ROOT/"checks/run_latent_forge_full_gpu.py"),str(path)],
                        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace") as proc:
                        for line in proc.stdout:
                            evidence.write(line);evidence.flush()
                            events.put(("line",line.rstrip()))
                        events.put(("done",proc.wait()))
            except Exception as e:
                events.put(("line",str(e)));events.put(("done",1))
        threading.Thread(target=worker,daemon=True).start()
    def poll():
        nonlocal running
        while True:
            try:kind,value=events.get_nowait()
            except queue.Empty:break
            if kind=="line":write(value)
            else:
                running=False
                start_btn.configure(state="normal");load_btn.configure(state="normal")
                write(f"Process exited {value}. "+("Qualification report saved." if value==0 else "Not qualified; inspect qualification.log."))
        root.after(150,poll)
    def close():
        if running:
            messagebox.showinfo("Qualification running","Wait for the current research process to exit before closing this window.")
        else:root.destroy()
    load_btn=ttk.Button(buttons,text="Load configuration…",command=load_config);load_btn.pack(side="left")
    start_btn=ttk.Button(buttons,text="Start GPU qualification",command=start);start_btn.pack(side="right")
    root.protocol("WM_DELETE_WINDOW",close)
    poll();root.mainloop()


if __name__=="__main__":
    main()
