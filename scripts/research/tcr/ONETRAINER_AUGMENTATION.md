# OneTrainer / MGDS augmentation reference

Inspected the upstream OneTrainer DataLoaderText2ImageMixin and MGDS ScaleCropImage, RandomRotate, RandomFlip and RandomMaskRotateCrop implementations on 2026-12-09.

- https://github.com/Nerogar/OneTrainer/blob/master/modules/dataLoader/mixin/DataLoaderText2ImageMixin.py
- https://github.com/Nerogar/mgds/blob/master/src/mgds/pipelineModules/ScaleCropImage.py
- https://github.com/Nerogar/mgds/blob/master/src/mgds/pipelineModules/RandomRotate.py
- https://github.com/Nerogar/mgds/blob/master/src/mgds/pipelineModules/RandomFlip.py
- https://github.com/Nerogar/mgds/blob/master/src/mgds/pipelineModules/RandomMaskRotateCrop.py

OneTrainer selects a random crop offset from the available scaled image extent. With jitter off it uses a centered crop. It shares the same random rotation or flip across the relevant image and mask tensors. Random rotation samples a bounded angle; random horizontal flip is a Bernoulli 0.5 choice. Mask-focused rotation/cropping uses foreground bounds. Its image variation cache allows multiple precomputed augmentation draws.

Fizgig's targeted repeats require additional constraints: preserve the reviewed target/content boxes, keep output sampling inside valid image content, never introduce artificial padded corners, and bind review to source and mask identity. The crop jitter implementation now samples the feasible source-space slack after rotation/zoom; it also protects the high-weight extent of a nonuniform training mask. No upstream source was copied. This is a backend improvement; it does not enable the still-disabled Workbench geometry/flip controls. Existing flip mode continues to require explicit mirror-safe review and a pinned text detector. Do not equate a negative detector result with proof that an image is text-free.

Remaining integration: independent checkboxes including combined photometric/geometric operations, actual derivative thumbnails and review controls, source-bound review evidence, detector integration and safe fallback/reporting for rejected transforms, cache/resume and desktop verification.
