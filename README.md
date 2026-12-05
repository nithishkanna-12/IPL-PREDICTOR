# 🏏 IPL Powerplay Match Winner Predictor

An interactive Machine Learning web application that predicts IPL match-winning probabilities using Powerplay performance, team strengths, historical match statistics, and match situations.

The application uses **Random Forest Classification** to analyze batting and bowling teams and estimate their winning chances after the first six overs.

## 🌐 Live Demo

**[Click here to explore the IPL Powerplay Predictor](https://ipl-powerplay-predictor.streamlit.app/)**

## 📌 Project Overview

The IPL Powerplay Match Winner Predictor is a machine learning-based application designed to analyze cricket match situations and estimate the probability of winning for both teams.

Users can select batting and bowling teams, enter the score and wickets after six overs, and provide the target score when chasing.

Based on these inputs, the application generates winning probabilities, identifies the projected winner, and provides interactive visualizations and historical insights.

## ✨ Key Features

- **Match Winner Prediction:** Predicts winning probabilities for batting and bowling teams using Random Forest Classification.
- **Two Innings Modes:** Supports both batting-first and chasing-target scenarios.
- **10 IPL Teams:** Compare the strengths of the active IPL franchises.
- **Interactive Match Inputs:** Select teams, runs, wickets, and target scores.
- **Powerplay Scenario Presets:** Explore different match situations using predefined scenarios.
- **Win Probability Analysis:** Displays the projected winner and winning percentages.
- **What-If Analysis:** Understand how an additional 10 runs or one more wicket can affect winning chances.
- **Historical IPL Analytics:** Analyze historical team performance and head-to-head records.
- **Interactive Visualizations:** Explore win probability charts, score-versus-wickets heatmaps, and feature importance charts.
- **Model Explainability:** Understand the relative influence of different prediction features.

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
| Match Prediction | Displays projected winner and win probability |
| Win Probability Chart | Compares both teams' winning chances |
| What-If Analysis | Shows the impact of additional runs and wickets |
| Score vs. Wickets Guide | Displays a win probability heatmap |
| Head-to-Head Analytics | Compares historical team performance |
| Historical Trends | Analyzes winning rates across Powerplay score ranges |
| Model Insights | Displays feature importance |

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

## 🔮 Future Enhancements

- Add player-level performance analysis.
- Include live IPL match data integration.
- Improve prediction performance through model evaluation and tuning.
- Add more detailed team and player statistics.
- Introduce ball-by-ball match outcome predictions.

## ⚠️ Disclaimer

This application provides machine learning-based estimates using historical data and selected match conditions. Predictions are probabilistic estimates and do not guarantee actual match results.

## 👨‍💻 Developed By

**Nithish Kanna**

GitHub: [nithishkanna-12](https://github.com/nithishkanna-12)

Project: [IPL Predictor Repository](https://github.com/nithishkanna-12/IPL-PREDICTOR)

---

⭐ If you find this project interesting, consider giving the repository a star!