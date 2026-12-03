# SMS Spam Detection with Competitive Learning and K-Means

This project compares winner-takes-all competitive learning with standard
K-Means clustering on the UCI SMS Spam Collection dataset.

## Project overview

SMS messages are converted into normalized 300-feature TF-IDF vectors. Two
unsupervised algorithms then partition the messages into clusters:

- Winner-takes-all competitive learning implemented with NumPy
- Standard K-Means implemented with scikit-learn

The ham/spam labels are used only after clustering to evaluate and compare
the resulting partitions.

## Individual configuration

- USN: `4GW23CI029`
- Random seed: `29`
- TF-IDF features: `300`
- Competitive-learning learning rate: `0.08`
- Maximum competitive-learning epochs: `25`

## Files

- `SMS_Spam_Competitive_Learning.ipynb` - original notebook
- `SMS_Spam_Competitive_Learning_executed.ipynb` - notebook with execution output
- `SMS_Spam_Assignment_Report.pdf` - assignment report
- `cluster_comparison.png` - cluster visualization
- `competitive_convergence.png` - prototype convergence graph
- `confusion_matrices.png` - aligned confusion matrices
- `create_assignment.py` - generates the assignment notebook
- `create_report.py` - generates the PDF report

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook
```

Open `SMS_Spam_Competitive_Learning.ipynb` and run every cell from top to bottom.
The notebook downloads the SMS Spam Collection dataset directly from UCI.

## Dataset

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
contains 5,574 SMS messages labelled as ham or spam. It is distributed under the
Creative Commons Attribution 4.0 International license.
