# 🏏 IPL Match Winner & Ball-by-Ball Predictor

An interactive Machine Learning web application that predicts IPL match-winning probabilities at any stage of a cricket match using historical IPL data, ball-by-ball statistics, and Random Forest Classification.

Built using Python, Streamlit, Pandas, NumPy, Plotly, and Scikit-learn.

## 🌐 Live Application

**[🚀 Launch IPL Match Winner Predictor](https://ipl-powerplay-predictor.streamlit.app/)**

## 📌 Project Overview

The IPL Match Winner & Ball-by-Ball Predictor is a machine learning-based cricket analytics application designed to estimate the winning probabilities of two competing IPL teams.

Unlike traditional Powerplay prediction systems, this application allows users to predict match outcomes at **any stage of the 20-over innings (0.1 to 20.0 overs)**.

Users can select batting and bowling teams, choose the innings situation, enter the current score, wickets lost, completed overs, and target score.

The application processes these inputs through trained Random Forest models and displays predicted winning probabilities, projected winners, match insights, and interactive visualizations.

## ✨ Key Features

### 1. Match Winner Prediction
- Predict winning probabilities for both teams.
- Supports first-innings and second-innings scenarios.
- Predicts match outcomes at any over and ball.
- Displays the projected winner and winning percentage.
- Calculates current run rate and required run rate.

### 2. Flexible Overs Selection
- Removed the restriction to the first six Powerplay overs.
- Supports match situations from 0.1 to 20.0 overs.
- Allows users to select completed overs and balls in the current over.
- Supports Powerplay, Middle Overs, and Death Overs scenarios.

### 3. Ball-by-Ball Prediction
- Simulates the impact of the next delivery.
- Compares possible outcomes such as dot ball, single, four, six, and wicket.
- Displays how each outcome affects the batting team's winning probability.
- Includes historical IPL ball-by-ball match replay.
- Provides an interactive win probability timeline.

### 4. Player Performance Analytics
- Top run scorers.
- Top wicket takers.
- Batting average and strike rate.
- Bowling economy and bowling average.
- Boundary percentage and dot-ball percentage.
- Player performance by match phase.
- Batter-versus-bowler head-to-head analysis.

### 5. Detailed Team Statistics
- Historical batting and bowling performance.
- Powerplay, Middle Overs, and Death Overs analysis.
- Team batting run rate and bowling economy.
- Season-by-season winning percentage.
- Historical head-to-head comparison.
- Performance summary of active IPL franchises.

### 6. Live IPL Match Integration
- Fetches cricket match updates through ESPNcricinfo RSS.
- Identifies IPL-related match updates.
- Attempts to extract match details from live score headlines.
- Allows compatible parsed match situations to be loaded into the predictor.
- Checks the availability of the official Cricsheet IPL historical archive.

*Live feed availability and score parsing depend on the external RSS source.*

### 7. Machine Learning Model Evaluation
- Random Forest model benchmarking.
- Separate first-innings and second-innings models.
- Accuracy comparison.
- ROC-AUC evaluation.
- Log-loss and Brier score analysis.
- Probability calibration curves.
- Feature importance visualization.
- Evaluation using a temporal train/test split.

## 🧠 Machine Learning Approach

This project uses **Random Forest Classification** from Scikit-learn.

Two separate prediction models are trained:

**1. Second-Innings Chase Model**

Predicts the winning probability when a team is chasing a target.

Important features include:
- Current score
- Wickets lost
- Balls bowled
- Balls remaining
- Current run rate
- Target score
- Runs remaining
- Required run rate
- Run rate difference
- Wickets remaining
- Batting and bowling teams

**2. First-Innings Model**

Predicts the winning probability when a team is batting first.

Important features include:
- Current score
- Wickets lost
- Balls bowled
- Balls remaining
- Current run rate
- Projected final score
- Wickets remaining
- Batting and bowling teams

The models are trained using historical IPL ball-by-ball deliveries and cached using Streamlit to improve application performance.

## 📊 Technologies Used

| Technology | Application |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical operations |
| Plotly | Interactive visualizations |
| Scikit-learn | Random Forest machine learning |
| JSON | Model evaluation report handling |
| XML | Cricket RSS feed parsing |
| Git & GitHub | Version control and source code management |
| Streamlit Community Cloud | Application deployment |

## 📁 Project Structure

```text
IPL-PREDICTOR/
│
├── app.py
├── requirements.txt
├── README.md
│
├── matches.csv
├── deliveries.csv
│
├── model_eval.json
├── ipl_model.pkl
│
├── IPL.ipynb
│
└── .streamlit/
```

**File descriptions:**

- `app.py` – Main Streamlit application and prediction logic.
- `requirements.txt` – Required Python dependencies.
- `matches.csv` – Historical IPL match information.
- `deliveries.csv` – Historical ball-by-ball IPL data.
- `model_eval.json` – Precomputed model evaluation report used by the dashboard.
- `ipl_model.pkl` – Model artifact retained in the project.
- `IPL.ipynb` – Jupyter Notebook for analysis and experimentation.
- `.streamlit/` – Streamlit configuration files, if used.

## 📂 Dataset Information

The application uses two historical IPL datasets:

**1. matches.csv**

Contains match-level information such as:
- Match ID
- Season
- Match date
- Participating teams
- Winning team
- Venue and city
- Player of the match

**2. deliveries.csv**

Contains ball-by-ball information such as:
- Match ID
- Innings
- Batting team
- Bowling team
- Over and ball
- Batter and bowler
- Runs scored
- Wickets and dismissal information

The application uses these datasets to calculate player statistics, team performance, historical match results, and train the prediction models.

## ⚙️ Installation and Setup

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/nithishkanna-12/IPL-PREDICTOR.git
```

### Step 2: Navigate to the Project Directory

```bash
cd IPL-PREDICTOR
```

### Step 3: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

### Step 6: Open the Application

Open the following URL in your browser:

```text
http://localhost:8501
```

Make sure `matches.csv` and `deliveries.csv` are available in the project root directory.

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

Deployment workflow:

1. Source code is maintained in GitHub.
2. Streamlit Community Cloud connects to the GitHub repository.
3. Dependencies are installed using `requirements.txt`.
4. The application runs using `app.py`.
5. New commits pushed to the connected branch trigger automatic redeployment.

**Live URL:** https://ipl-powerplay-predictor.streamlit.app/

## 🎯 Project Objectives

- Apply machine learning to real-world cricket analytics.
- Predict IPL match outcomes using historical match data.
- Understand the impact of runs, wickets, overs, and match situations.
- Perform player-level and team-level statistical analysis.
- Develop interactive dashboards using Streamlit.
- Evaluate machine learning models using classification metrics.
- Deploy a complete Python machine learning application online.

## 🔮 Future Enhancements

- Integrate more reliable structured live cricket score APIs.
- Add player-specific features to the match prediction models.
- Explore advanced algorithms such as XGBoost and LightGBM.
- Improve model calibration and prediction reliability.
- Include venue and pitch condition analysis.
- Add interactive player comparison dashboards.
- Explore more detailed ball-by-ball outcome models.

## ⚠️ Disclaimer

This application generates estimated winning probabilities based on historical IPL data and selected match conditions.

Predictions are machine learning estimates and do not guarantee actual match results. Live cricket information depends on the availability and accuracy of external data sources.

## 👨‍💻 Developed By

**Nithish Kanna**

GitHub: https://github.com/nithishkanna-12

Project Repository: https://github.com/nithishkanna-12/IPL-PREDICTOR

Live Application: https://ipl-powerplay-predictor.streamlit.app/

---

⭐ If you find this project interesting, please consider giving the repository a star!