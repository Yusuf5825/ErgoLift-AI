"""Otonom Etiketleme İçin gerekli  features"""

import numpy as np

def calculate_angle(a, b, c):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba)
        * np.linalg.norm(bc)
    )

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(ba, bc) / denominator

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def knee_flexion(hip, knee, ankle):

    return 180 - calculate_angle(
        hip, knee, ankle
    )


def trunk_inclination(shoulder, hip):

    shoulder = np.asarray(shoulder)
    hip = np.asarray(hip)

    vertical = hip + np.array([0, -100])

    return calculate_angle(
        shoulder,
        hip,
        vertical
    )
def classify_lifting(knee, trunk):

    if not np.isfinite([knee, trunk]).all():
        return "uncertain"

    if knee >= 110 and trunk <= 40:
        return "squat"

    elif knee <= 45 and trunk >= 60:
        return "stoop"

    elif 60 <= knee < 110 and 25 <= trunk <= 70:
        return "semi_squat"

    return "uncertain"