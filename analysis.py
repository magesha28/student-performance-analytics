# analysis.py — Student Performance Analytics

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from cassandra.cluster import Cluster

# ── 1. LOAD DATASET ──────────────────────────────────────
df = pd.read_csv('xAPI-Edu-Data.csv')
print("Columns:", df.columns.tolist())
print(df.head())

# ── 2. STORE IN CASSANDRA ────────────────────────────────
cluster = Cluster(['127.0.0.1'])
session = cluster.connect()

session.execute("""
    CREATE KEYSPACE IF NOT EXISTS student_ks
    WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1}
""")
session.set_keyspace('student_ks')

session.execute("""
    CREATE TABLE IF NOT EXISTS students (
        id int PRIMARY KEY,
        gender text,
        grade_id text,
        raised_hands int,
        visited_resources int,
        announcements_view int,
        discussion int,
        class text
    )
""")

for i, row in df.iterrows():
    session.execute("""
        INSERT INTO students (id, gender, grade_id, raised_hands,
            visited_resources, announcements_view, discussion, class)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """, (i, row['gender'], row['GradeID'], int(row['raisedhands']),
          int(row['VisITedResources']), int(row['AnnouncementsView']),
          int(row['Discussion']), row['Class']))

print("✅ Data stored in Cassandra!")

# ── TASK 1: TOP PERFORMERS ───────────────────────────────
top = df[df['Class'] == 'H']  # H = High grade
print(f"\nTop performers: {len(top)} students")

plt.figure(figsize=(8,5))
df['Class'].value_counts().plot(kind='bar', color=['green','orange','red'])
plt.title('Student Performance Distribution')
plt.xlabel('Performance Level (H=High, M=Medium, L=Low)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('screenshots/task1_top_performers.png')
plt.show()

# ── TASK 2: ATTENDANCE vs MARKS ──────────────────────────
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='raisedhands', y='VisITedResources',
                hue='Class', palette={'H':'green','M':'orange','L':'red'})
plt.title('Attendance Engagement vs Resource Visits (by Grade)')
plt.xlabel('Raised Hands (Attendance Proxy)')
plt.ylabel('Visited Resources')
plt.tight_layout()
plt.savefig('screenshots/task2_attendance_vs_marks.png')
plt.show()

# ── TASK 3: PREDICT FAILING STUDENTS ─────────────────────
df['fail'] = (df['Class'] == 'L').astype(int)
features = ['raisedhands','VisITedResources','AnnouncementsView','Discussion']
X = df[features]
y = df['fail']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n📊 Prediction Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(6,4))
pd.Series(y_pred).value_counts().plot(kind='bar', color=['green','red'])
plt.title('Predicted: Passing vs Failing Students')
plt.xticks([0,1], ['Passing','Failing'], rotation=0)
plt.tight_layout()
plt.savefig('screenshots/task3_predictions.png')
plt.show()

print("\n✅ All tasks complete! Screenshots saved.")
cluster.shutdown()