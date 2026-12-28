# Put the dashboard online (so your supervisor can open it on her laptop or phone)

You get a link like https://your-app-name.streamlit.app that works in any browser. It is free.

## Before you start
- Make a free GitHub account at https://github.com (use any email).
- Make a free Streamlit account by clicking "Sign in with GitHub" at https://share.streamlit.io
- On your computer, run the dashboard once (train.py included) so the `models/` folder has files in it.

## Step 1. Pin the library versions (so the saved model loads online)
In the VS Code terminal (with (venv) showing) run:
    pip freeze | findstr /i "streamlit pandas numpy scikit-learn xgboost plotly joblib openpyxl"
Copy each version into requirements.txt, e.g. change  xgboost>=2.0  to  xgboost==2.1.4  (use YOUR numbers).
If you skip this, the app still works: it will offer a "Train the model now" button online.

## Step 2. Upload the project to GitHub (easiest way: GitHub Desktop)
1. Install GitHub Desktop (https://desktop.github.com) and sign in.
2. File > Add local repository > choose the water_dashboard folder. If it says "not a git repository",
   click "create a repository" and accept the defaults.
3. Check that the left list includes app.py, utils.py, requirements.txt, pages_code, src, data and models
   (the venv folder must NOT be there: .gitignore already hides it).
4. Type a summary such as "first version" and click "Commit to main".
5. Click "Publish repository". Untick "Keep this code private" ONLY if you want it public.
   Streamlit Community Cloud can also deploy from a private repository once you allow it access.

## Step 3. Create the app
1. Go to https://share.streamlit.io and click "Create app" > "Deploy a public app from GitHub".
2. Repository: pick water_dashboard. Branch: main. Main file path: app.py.
3. Open "Advanced settings" and choose Python 3.11 (or the version you use locally).
4. Click Deploy. The first build takes 2 to 5 minutes. Then copy the link and send it to your supervisor.

## Updating it later
Change the files on your computer, then in GitHub Desktop click "Commit to main" and "Push origin".
The online app updates itself within a minute.

## Things to know
- Free apps go to sleep when nobody opens them for a while. The first visit then takes about 30 seconds
  (click "Yes, get this app back up!"). Open it yourself a few minutes before a meeting.
- On a phone the navigation menu is behind the small arrow (>) at the top-left corner.
- Privacy: today the app only contains public data and placeholder values. Real AKSB data may be confidential.
  Before you upload AKSB data, ask AKSB whether it may be hosted online, keep the repository private, and in the
  app's Share menu restrict viewing to named email addresses (check the current options on Streamlit's site).
- If the build fails, open "Manage app" > logs and send me the red error text.

## Other options if you cannot use Streamlit Cloud
- Hugging Face Spaces (free, Streamlit supported).
- A temporary link from your own computer while it is running: `streamlit run app.py` plus a tunnel such as
  cloudflared (the link stops working when you close your laptop).
