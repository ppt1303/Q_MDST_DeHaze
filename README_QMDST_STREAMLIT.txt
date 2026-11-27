Q-MDST STREAMLIT DASHBOARD
==========================

1. Copy app.py and requirements_qmdst_streamlit.txt into the root of:
   C:\Users\admin\OneDrive\Documents\Quantum ML\MDST-Dehaze

   The app.py file must sit beside the folders:
   models, configs, results, datasets, metrics.

2. Open PowerShell at the project root and install the UI dependencies
   into the existing 6-qubit environment:

   uv pip install --python .venv6q/Scripts/python.exe -r .\requirements_qmdst_streamlit.txt

   The existing .venv6q should retain its current PyTorch + CUDA and
   PennyLane installation. The requirements file adds the Streamlit UI
   dependencies only.

3. Start the dashboard:

   .\.venv6q\Scripts\python.exe -m streamlit run .\app.py

4. In the browser:
   - Upload a hazy image.
   - Optionally upload the matching clear/reference image.
   - Choose Best PSNR or Best SSIM for both quantum models.
   - Click "Khử sương bằng cả 3 mô hình".

CHECKPOINTS USED
----------------
Classical:
results/checkpoints/QMDST_Research_v1/H2C_Classical/Sen_Best_PSNR.pth

Shared decoder:
results/checkpoints/QMDST_Research_v1/Tde.pth

4-Qubit:
results/checkpoints/QMDST_Research_v1/QH2C_Hybrid_Full_v1/QSen_Best_PSNR.pth
or QSen_Best_SSIM.pth

6-Qubit:
results/checkpoints/QMDST_Research_v1/QH2C_Hybrid_6Q_Full_v1/QSen_Best_PSNR.pth
or QSen_Best_SSIM.pth

NOTES
-----
- Inference only. The app does not train or overwrite checkpoints.
- The app uses 256x256 tiles with 32-pixel overlap and averages overlapping
  predictions.
- PSNR/SSIM for an uploaded photo require a corresponding clear reference
  image with exactly the same dimensions.
- Without a clear reference, the app displays the stored validation
  benchmark (175 patches / 5 scenes), clearly separated from per-image metrics.
- Per-image metrics first attempt to use the project's metrics.metrics
  implementation, matching the existing evaluation scripts; scikit-image
  is the fallback.
