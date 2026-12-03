from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.units import inch


ROOT = Path(__file__).resolve().parent
pdf_path = ROOT / "SMS_Spam_Assignment_Report.pdf"

doc = SimpleDocTemplate(str(pdf_path), pagesize=A4,
                        rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=42)
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CenterTitle", parent=styles["Title"], alignment=TA_CENTER,
                          fontSize=20, leading=24, spaceAfter=12))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9, leading=12))
story = []

story += [
    Spacer(1, 0.5*inch),
    Paragraph("Competitive Learning and K-Means<br/>SMS Spam Classification", styles["CenterTitle"]),
    Spacer(1, 0.15*inch),
    Paragraph("<b>Module 3 — Neural Networks</b>", styles["Heading2"]),
    Spacer(1, 0.15*inch),
    Paragraph("<b>Student number:</b> 29", styles["Heading3"]),
    Paragraph("<b>USN:</b> 4GW23CI029", styles["Heading3"]),
    Spacer(1, 0.2*inch),
    Paragraph("Individual modification: NumPy competitive learning uses USN-derived seed 29, "
              "300 TF-IDF features, learning rate 0.08, and 25 maximum epochs.", styles["BodyText"]),
    Spacer(1, 0.5*inch),
    Paragraph("Submitted: 02 November 2026", styles["BodyText"]),
    PageBreak(),
]

story += [
    Paragraph("1. Objective and Dataset", styles["Heading1"]),
    Paragraph("The objective is to compare winner-takes-all competitive learning with standard "
              "K-Means on a two-class SMS text dataset. Competition is unsupervised; labels are "
              "used only to interpret and evaluate the resulting partitions.", styles["BodyText"]),
    Spacer(1, 8),
    Paragraph("Dataset: SMS Spam Collection, UCI Machine Learning Repository. "
              "Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection. "
              "The original dataset is distributed under Creative Commons Attribution 4.0 International "
              "(CC BY 4.0). It contains tagged SMS messages labelled <i>ham</i> or <i>spam</i>. "
              "Dataset authors: Tiago Almeida and José María Hidalgo; data description reference "
              "Almeida, Hidalgo & Yamakami, 2011.", styles["Small"]),
    Spacer(1, 12),
    Paragraph("2. Text Vectorization", styles["Heading1"]),
    Paragraph("Messages are transformed with scikit-learn TF-IDF using lowercase conversion, "
              "English stop-word removal, 1–2 word n-grams, sublinear term frequency and a 300-feature "
              "limit. Feature rows are L2-normalized so that Euclidean prototype distance remains meaningful. "
              "No message content is converted into the supervised features used by the algorithms.", styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("3. Algorithms", styles["Heading1"]),
    Paragraph("<b>Winner-takes-all competitive learning:</b> prototypes are initialized from the data. "
              "For each normalized sample, the nearest prototype is selected. Only that winner moves toward "
              "the sample by w_new = w_old + eta(x - w_old), with eta = 0.08.", styles["BodyText"]),
    Spacer(1, 6),
    Paragraph("<b>K-Means:</b> samples are assigned to nearest centroids and every centroid is recomputed "
              "as the mean of its assigned samples. The implementation uses scikit-learn K-Means with "
              "k-means++ initialization, 20 runs and seed 29.", styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("4. Expected Output and Analysis", styles["Heading1"]),
]

for image_name, caption in [
    ("cluster_comparison.png", "Figure 1: TF-IDF PCA projection and clusters."),
    ("competitive_convergence.png", "Figure 2: Competitive-learning prototype convergence."),
    ("confusion_matrices.png", "Figure 3: Confusion matrices after best permutation-based label alignment."),
]:
    image_path = ROOT / image_name
    if image_path.exists():
        story.append(Image(str(image_path), width=6.6*inch, height=3.0*inch))
        story.append(Paragraph(caption, styles["Small"]))
        story.append(Spacer(1, 8))

story += [
    PageBreak(),
    Paragraph("5. Experimental Comparison", styles["Heading1"]),
    Paragraph("The final numeric values are printed and tabulated in the executed notebook. "
              "Because cluster numbers are arbitrary, labels were aligned to the ham/spam classes with "
              "the best permutation before accuracy and confusion matrices were computed. Raw cluster "
              "agreement and Adjusted Rand Index were also recorded without supervised label mapping.",
              styles["BodyText"]),
    Spacer(1, 10),
    Paragraph("Interpretation guidance:", styles["Heading2"]),
    Paragraph("• Adjusted Rand Index close to 1 indicates highly similar partitions after correction for chance.<br/>"
              "• Purity measures whether clusters contain predominantly one class; it is not a classification accuracy.<br/>"
              "• A lower competitive-learning objective indicates converging prototypes.<br/>"
              "• PCA is used only for plotting; all clustering uses the 300-dimensional TF-IDF representation.",
              styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("6. Short Viva Questions", styles["Heading1"]),
    Paragraph("1. What does winner-takes-all mean?<br/>"
              "Only the nearest prototype receives the weight update for a training sample.<br/><br/>"
              "2. How do competitive learning and K-Means update prototypes differently?<br/>"
              "Competitive learning uses one online sample to update one winner; K-Means batch-updates all "
              "centroids from their assigned samples.<br/><br/>"
              "3. Why is text vectorized using TF-IDF?<br/>"
              "It converts messages into numeric features and reduces the influence of very frequent words.<br/><br/>"
              "4. Why align cluster numbers with labels?<br/>"
              "Cluster IDs are arbitrary and are not class definitions.<br/><br/>"
              "5. Which plot uses PCA?<br/>"
              "Only the two-dimensional visualization; clustering runs in the full TF-IDF space.",
              styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("7. Source and License Attribution", styles["Heading1"]),
    Paragraph("UCI SMS Spam Collection:<br/>"
              "Almeida, T.A., Hidalgo, J.M.G. (2011). <i>SMS Spam Collection</i>. "
              "UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. "
              "Licensed under CC BY 4.0. Scikit-learn and NumPy are used under their respective BSD licenses.",
              styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("8. Reproducibility", styles["Heading1"]),
    Paragraph("Run every cell of <b>SMS_Spam_Competitive_Learning.ipynb</b> in Google Colab in order. "
              "The notebook downloads the dataset directly, prints package-independent assignment counts and "
              "metrics, displays the prototype-update demonstration, and saves the three figures used in this report.",
              styles["BodyText"]),
]

doc.build(story)
print(f"Created {pdf_path}")
