# SmartSurveilX

**SmartSurveilX** is a modular Streamlit-based real-time surveillance dashboard.
Developed by **Rajababu Ray**.

## Quick start
1. Place your trained models in `models/`:
   - `models/best150.pt`  (fight/person model)
   - `models/best.pt`     (fire/smoke model)
2. Create a virtual environment (recommended) and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .\.venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Notes
- Model files are intentionally included as empty placeholders. Replace them with your trained `.pt` files.
- Paths are relative so you can move the project folder freely.
- If you use CUDA, ensure a compatible version of PyTorch is installed for your GPU.

## Credits
- Developed by **Rajababu Ray**
