
def classify_severity(severity_index):

    if severity_index >= 0.60:
        return "P1 - CRITICAL"

    elif severity_index >= 0.30:
        return "P2 - MODERATE"

    else:
        return "P3 - LOW"