# WP00 independent boundary review 01

2026-11-19. Reviewer wp00_boundary. Recommendation **FAIL** pending the historical weight inventory and fresh review. Review scopes are `fit_scope=[] support_scope=[] query_scope=[]`. I inspected intake, source, configurations, test code, ledgers and actual resource metadata. Outer-score files remained closed.

| Severity | Finding | Required disposition |
|---|---|---|
| Major | The 650-entry manifest covers selected pretrained snapshots and feature stores but omits historical fitted checkpoint candidates under declared project roots. A filename-only scan finds 333 candidate weight files in the pdmfm runs directory and 101 in rulfuse runs. Some are fixtures. Real examples include pdmfm milling/nonastreda-oof-v4/fold3/final.last.pt. No existing entry identifies these checkpoints or records their rejection. | Inventory or explicitly quarantine relevant weight artifacts, document the scope of exclusions and the identity and training-unit provenance behind each disposition. Keep score files closed and avoid deserializing untrusted weights. Add a check against silently dropping this artifact class. |
| Minor | RUN_PLAN says reproduction requires no external weights or datasets, although its commands access files under the external D: project roots. The architecture audit calls the fourth indexed force channel an axis of its three-dimensional array. | Specify which local resources are required and describe the magnitude channel accurately. |

I independently compared the file body to the final pasted Markdown bytes, recomputed every listed SHA-256 in status/WP00.json and found all 18 matched. The source verification tests checked 51 pinned Git blobs. Direct cache metadata inspection confirms the 9×768 historical DINO-B shape with 224×672 tool resizing and the 4×512 historical Mantis representation. The six WP00 checks exercise their stated scope. The freeze records five quality fields per modality and separate fit/support/query namespaces. Further gates for lifecycles, extraction and science remain pending.

| Reviewed artifact | SHA-256 |
|---|---|
| Contract | 4f4a9bfa4c1a16c2d745abcd4fb1f640959f8a5954afbd87cd72d0721efd7a05 |
| REUSE_MANIFEST.json | d534ec77d4062c89eded61896fa4e9006bcd2a782fc31fbd713f39eaf529c31b |
| configs/quality.yaml | 70e74a7df2077bc7e71151d5c1d1f810c62de26145c7093c553d1f5f8c7a7fe4 |
| configs/baseline.yaml | a1701e58c55642923970dc9359314fcd5af62407d8c1ed8a9b49edf7faa01b5f |
| status/WP00.json at review | 8e085deab6006ad96290ad8fdc11a48f7bb449e57ea7261a184d4e1ff187e306 |

Commands executed from the new workspace include the following. The manifest verification and metadata inspections used Python hashlib/json/pathlib and PowerShell Get-Content respectively.

~~~powershell
& 'D:\Project14\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v
& 'D:\Project14\.venv\Scripts\python.exe' -B scripts/wp00_preflight.py
rg --files --hidden '..\RUL Model\runs' -g '*.pt' -g '*.pth' -g '*.ckpt' -g '*.safetensors'
rg --files --hidden '..\Multimodal AI for Predictive Maintenance\runs' -g '*.pt' -g '*.pth' -g '*.ckpt' -g '*.safetensors'
~~~

All four commands succeeded. Six tests passed in 4.521 seconds. The real CPU probe found 512 Nonastreda labels and tool photos, 1,803 MATWI metadata rows and finite Fx/Fy/Fz for its 256-sample prefix. Its gradient was 6.0 and GPU usage was zero. No model was fitted. The material inventory correction requires a new independent reviewer under §0.
