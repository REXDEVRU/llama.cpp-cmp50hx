# CMP 50HX model profiles

[Build and start the server](../../README.md#4-run-a-tuned-profile). Each file is a standalone router preset. Use its filename without `.ini` as the model ID. Download weights separately and edit the absolute paths before use. The matching GGUF, projector and draft filenames appear in each file. Keep both Qwen4 shards in the same directory. DFlash needs the indicated local-head draft. MTP requires a compatible model with the MTP head. For a text-only deployment you can remove `mmproj` and image options.

The table lists the requested **total** contexts, including both slots on Muse. The files retain the original profile IDs even when the configured limit differs from the name. The benchmark host had three 20 GiB GPUs and 32 GiB of host RAM. Cache budgets are in MiB. Check the available VRAM and host memory before starting. On a smaller machine lower `c` and `cache-ram` first. Tensor split mode does not support automatic fitting in this revision. A fit warning can precede a successful load. Verify the loaded context and check memory on each GPU. The Qwen4 CPU tensor override and the model-specific tensor splits affect memory placement.

The [automatic policy](../README.md#automatic-server-settings) checks the requested context before alignment. Qwen4 Q6 MTP requests 490,000 tokens and reports 490,240 on the test host. The 256K Qwen3.8 Q8 MTP preset requests local NCCL placement automatically on the supported two-node machine. Changing its context disables this extra placement rule. Qwen4 Q6 MTP uses the default NCCL placement at both context sizes. The batch columns show the INI values. The effective microbatch cannot exceed the batch size.

| Preset | Requested context | Slots | Draft | Batch / microbatch |
| --- | ---: | ---: | --- | ---: |
| [qwen38-27b-q6-k-xl](qwen38-27b-q6-k-xl.ini) | 262,144 | 1 | None | 1024 / 1024 |
| [qwen38-27b-q6-k-xl-512k](qwen38-27b-q6-k-xl-512k.ini) | 524,288 | 1 | MTP x4 | 512 / 1024 |
| [qwen38-27b-q8-k-xl](qwen38-27b-q8-k-xl.ini) | 262,144 | 1 | MTP x4 | 1024 / 1536 |
| [qwen38-27b-q8-k-xl-512k](qwen38-27b-q8-k-xl-512k.ini) | 480,000 | 1 | MTP x4 | 256 / 256 |
| [qwen4-35b-a3b-q4-k-xl](qwen4-35b-a3b-q4-k-xl.ini) | 524,288 | 1 | MTP x2 | 1024 / 1024 |
| [qwen4-35b-a3b-q6-k-xl-256k-mtp](qwen4-35b-a3b-q6-k-xl-256k-mtp.ini) | 262,144 | 1 | MTP x2 | 2048 / 2048 |
| [qwen4-35b-a3b-q6-k-xl-mtp](qwen4-35b-a3b-q6-k-xl-mtp.ini) | 490,000 | 1 | MTP x2 | 2048 / 816 |
| [qwen4-35b-a3b-q6-k-xl](qwen4-35b-a3b-q6-k-xl.ini) | 768,000 | 1 | DFlash x7 | 2048 / 816 |
| [qwen4-35b-a3b-q8-k-xl-mtp](qwen4-35b-a3b-q8-k-xl-mtp.ini) | 262,144 | 1 | MTP x2 | 1024 / 768 |
| [qwen4-35b-a3b-q8-k-xl](qwen4-35b-a3b-q8-k-xl.ini) | 262,144 | 1 | DFlash x7 | 1024 / 768 |
| [muse-glimmer-1.5-30b-q8_0](muse-glimmer-1.5-30b-q8_0.ini) | 1,048,576 | 2 | DFlash2 x15 | 2048 / 768 |
