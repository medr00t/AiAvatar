# AI Avatar — BLIP Image Captioning

## How to run

**1. Create a virtual environment**
```bash
python3 -m venv venv
```

**2. Activate it**
```bash
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Start the server**
```bash
uvicorn app:app --reload
```

**5. Open the app**
```
http://localhost:8000
```

> First run downloads the BLIP model weights (~990 MB) automatically and caches them. Every run after that starts instantly.

---

Every time you open a new terminal, just do steps 2 and 4.
