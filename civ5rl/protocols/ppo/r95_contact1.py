"""Matched contrasts for the R95 contact PPO experiment."""


def matched_contrasts(label):
    """Compare carry policies everywhere and half-turn resets on CPv2.06 Development."""
    contrasts = {"student-control": {"student": 1, "control": -1},
                 "student-r95": {"student": 1, "r95": -1}, "control-r95": {"control": 1, "r95": -1}}
    if label == "dev":
        contrasts.update({"student_half-control_half": {"student_half": 1, "control_half": -1},
                          "student_memory": {"student": 1, "student_half": -1},
                          "control_memory": {"control": 1, "control_half": -1},
                          "memory_difference": {"student": 1, "student_half": -1, "control": -1, "control_half": 1}})
    return contrasts
