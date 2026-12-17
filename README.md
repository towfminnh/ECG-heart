# TDM ECG

TDM ECG is a bilingual research demo for developers exploring automated classification of 12-lead ECGs. It shows what an ECG model predicts, where each classification threshold sits, and where the model can miss a label.

**Live demo:** [tdm-ecg.japanwest.cloudapp.azure.com](https://tdm-ecg.japanwest.cloudapp.azure.com/)

**Stack:** Python, FastAPI, ONNX Runtime on CPU, PostgreSQL, Docker Compose, Caddy, and an Azure Linux VM. The browser UI uses HTML, CSS, and JavaScript.

**What works**
- Run a public PTB-XL recording, inspect all 12 leads, and see five scores and thresholds.
- Review the Fold-10 evaluation, including a verified case where the model missed HYP.
- Test the team workspace, scoped API keys, and usage quotas with verified accounts.

**Next:** Connect an email provider for public signup, invitations, and password reset.

The demo is for research use.
