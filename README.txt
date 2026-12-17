MOODIFY AI — SIMPLE SETUP

DATA SOURCE
We use DEAM (Database for Emotional Analysis of Music). It contains 1,802 music excerpts with human emotional annotations. We use a precomputed acoustic-feature table of about 18.7 MB, not the original 1.3 GB audio archive. The training script downloads the small table and its feature dictionary automatically.
Source: https://cvml.unige.ch/databases/DEAM/
Feature table: https://github.com/asher0913/deam-song-level-features

IMPORTANT ABOUT ACCURACY
DEAM provides valence and arousal ratings. It does NOT provide direct ground-truth labels for all six requested moods. The model learns valence and arousal with Random Forest regression; the website translates those scores into Romantic, Nostalgic, Happy, Sad, Calm or Energetic using simple rules. Romantic and Nostalgic are approximate interpretations, not separately trained classes. Therefore do not claim perfect or guaranteed mood accuracy.

YOUR TWO SONGS
Copy Yuhi.mp3 and Treat You Better.mp3 into demo_songs. They are for demonstration after training; two songs are not enough to train a reliable six-class model.

WINDOWS / VS CODE STEPS
1. Extract MOODIFY_AI.zip.
2. Open VS Code -> File -> Open Folder -> select MOODIFY_AI.
3. Copy your two MP3 files into demo_songs.
4. Terminal -> New Terminal.
5. Run: py -m venv venv
6. Activate: .\venv\Scripts\Activate.ps1
   If blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   Then activate again.
7. Install: py -m pip install -r requirements.txt
8. Train: py train_model.py
   Wait for TRAINING COMPLETE. First run downloads around 18.7 MB plus a tiny feature dictionary.
9. Start: py app.py
10. Open http://127.0.0.1:5000 in your browser.
11. Upload Yuhi.mp3 or Treat You Better.mp3 and press ANALYZE MY MUSIC.

The model is trained and tested with a held-out 20% split. The printed MAE and R2 are actual test metrics, not invented values. The six mood names remain approximate because the source dataset does not label all six categories directly.

ONLINE AUDIO
Paste a direct HTTPS link to an audio file (such as a direct .mp3 link). YouTube and Spotify webpage links are not direct audio files and are not accepted.
