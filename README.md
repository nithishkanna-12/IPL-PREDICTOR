# 🏏 IPL Match Winner & Ball-by-Ball Predictor

An interactive Machine Learning web application that predicts IPL match-winning probabilities at **any over and ball (0.1–20.0)** using ball-by-ball match state, target chase dynamics, team strengths, player-level analytics, and live cricket score integration.

The application uses **tuned Random Forest Classification** trained on IPL 2008–2025 ball-by-ball records (`278,205` deliveries across `1,169` matches) to compare both batting and bowling teams at every stage of an innings.

## 🌐 Live Demo

**[Click here to explore the IPL Powerplay Predictor](https://ipl-powerplay-predictor.streamlit.app/)**

## 📌 Project Overview

The IPL Powerplay Match Winner Predictor is a machine learning-based application designed to analyze cricket match situations and estimate the probability of winning for both teams.

Users can select batting and bowling teams, enter the score and wickets after six overs, and provide the target score when chasing.

Based on these inputs, the application generates winning probabilities, identifies the projected winner, and provides interactive visualizations and historical insights.

## ✨ Key Features

- **All-Overs Match Prediction (0.1–20.0):** Predicts winning probabilities at any over and ball across Powerplay, Middle, and Death overs (no longer restricted to 6 overs).
- **Ball-by-Ball Outcome Predictions:** Next-delivery win probability impact (Dot, Single, Four, Six, Wicket) plus full historical ball-by-ball match replay worm charts.
- **Two Innings Modes:** Supports both chasing-target (2nd innings with Target, Runs Remaining, and Required Run Rate) and batting-first (1st innings) scenarios.
- **10 Active IPL Franchises:** Unified franchise names (`Delhi Capitals`, `Punjab Kings`, `Royal Challengers Bengaluru`, `Gujarat Titans`, `Lucknow Super Giants`, etc.) with mandatory batting vs. bowling team comparison.
- **Player-Level Performance Analysis:** Batting & bowling leaderboards, phase-by-phase strike rates and economies (`Powerplay 1–6`, `Middle 7–15`, `Death 16–20`), and Batter-vs-Bowler head-to-head stats.
- **Detailed Team Statistics:** Phase run-rate comparisons, season-by-season win trends (2008–2025), and franchise summary tables.
- **Live IPL Integration:** Fetches live cricket scoreboards from ESPNcricinfo RSS and verifies Cricsheet archive sync status.
- **Model Evaluation & Tuning:** Temporal holdout benchmark (`2008–2022` train vs `2023–2025` test) comparing Logistic Regression, HistGradientBoosting, and Tuned Random Forest with calibration curves.

## 🧠 Machine Learning Approach

This project uses the **Random Forest Classifier** from Scikit-learn.

Two separate models are trained:

1. **Chase Model:** Predicts winning probabilities when a team is chasing a target. It considers the target score, runs remaining, required run rate, Powerplay performance, and team strengths.
2. **First Innings Model:** Predicts winning probabilities when a team is batting first, using Powerplay performance and batting and bowling team strengths.

### Important Prediction Features

- Powerplay runs
- Wickets lost
- Run rate
- Batting pressure (runs per wicket)
- Target score (chasing scenario)
- Runs remaining
- Required run rate
- Batting team
- Bowling team

The models use 200 decision trees each and are cached to improve application performance.

## 📊 Dashboard Modules

| Module | Description |
|---|---|
| Match Winner & Next-Ball Impact | Live prediction at any over/ball with dot/1/4/6/wicket impact |
| Ball-by-Ball Predictor | Replay any 2008–2025 IPL match with a live win-probability worm chart |
| Player Performance | Batting/bowling leaderboards, phase breakdowns, and Batter vs. Bowler duels |
| Detailed Team Stats | Phase run rates, season-by-season win trends, and franchise table |
| Live IPL Integration | ESPNcricinfo live scores RSS feed and Cricsheet sync check |
| Model Evaluation & Tuning | Accuracy, ROC-AUC, Log-Loss, Brier Score, and calibration curves |

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application framework |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and Random Forest |
| Plotly | Interactive data visualizations |
| Pickle | Loading the pre-trained model |

## 📁 Project Structure

```text
IPL-PREDICTOR/
│
├── app.py
├── requirements.txt
├── matches.csv
├── deliveries.csv
├── ipl_model.pkl
├── IPL.ipynb
│
└── .streamlit/
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/nithishkanna-12/IPL-PREDICTOR.git
```

### 2. Navigate to the Project Folder

```bash
cd IPL-PREDICTOR
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

### 5. Open the Application

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open this URL in your browser to access the application.

## 📂 Dataset

The project uses two IPL historical datasets:

- **matches.csv:** Contains historical match information, including seasons, teams, and match winners.
- **deliveries.csv:** Contains ball-by-ball match information, including innings, batting teams, bowling teams, overs, runs, and wickets.

The application uses these datasets to calculate historical Powerplay statistics, team performance, head-to-head records, and train the prediction models.

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud** and connected to GitHub for source code management.

**Live Application:** https://ipl-powerplay-predictor.streamlit.app/

## 🎯 Project Objectives

- Apply machine learning to a real-world sports analytics problem.
- Understand how Powerplay performance affects match outcomes.
- Explore historical IPL statistics and team performance.
- Build interactive dashboards using Python and Streamlit.
- Develop practical skills in data analysis, machine learning, and application deployment.

## 🔮 Recently Implemented Enhancements

- ✅ Player-level performance analysis (batting, bowling, phase splits, batter vs. bowler).
- ✅ Live IPL match data integration (ESPNcricinfo RSS live feed & Cricsheet sync).
- ✅ Model evaluation and tuning (temporal 2023–2025 holdout benchmark & calibration).
- ✅ Detailed team phase and seasonal statistics.
- ✅ Ball-by-ball match outcome predictions & interactive over/ball selector (0.1–20.0).

## ⚠️ Disclaimer

This application provides machine learning-based estimates using historical data and selected match conditions. Predictions are probabilistic estimates and do not guarantee actual match results.

## 👨‍💻 Developed By

**Nithish Kanna**

GitHub: [nithishkanna-12](https://github.com/nithishkanna-12)

Project: [IPL Predictor Repository](https://github.com/nithishkanna-12/IPL-PREDICTOR)

---

⭐ If you find this project interesting, consider giving the repository a star!