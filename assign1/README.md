# LineWatch AI — Real-Time Conveyor Belt CCTV Analytics

End-to-end computer vision system that monitors a factory conveyor belt camera feed and outputs three live metrics:
1. **Total Objects Passed** (virtual counting line with hysteresis & anti-double-count).
2. **Per-Object Speed** (`cm/s` & `m/s` for every tracked item on the belt).
3. **Conveyor Belt Speed** (`cm/s`, `m/s`, and operational state: `RUNNING` / `SLOW` / `STOPPED`).


## Quick Start
```powershell
 Start the live web dashboard (http://127.0.0.1:8000)
.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8000
```
