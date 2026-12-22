
from river.drift import ADWIN, PageHinkley


class DDM:
    """
    Drift Detection Method.

    Monitors the model's prediction error rate.
    0 = correct prediction
    1 = incorrect prediction
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.error_sum = 0.0
        self.p_min = float("inf")
        self.s_min = float("inf")
        self.warning = False
        self.drift = False

    def update(self, error):
        self.n += 1
        self.error_sum += error

        p = self.error_sum / self.n

        # Standard deviation of the error rate
        s = (p * (1 - p) / self.n) ** 0.5

        if p + s < self.p_min + self.s_min:
            self.p_min = p
            self.s_min = s

        self.warning = False
        self.drift = False

        if self.n < 30:
            return self

        if p + s > self.p_min + 3 * self.s_min:
            self.drift = True

        elif p + s > self.p_min + 2 * self.s_min:
            self.warning = True

        if self.drift:
            self.reset()

        return self


class DriftDetectors:

    def __init__(self):
        self.adwin = ADWIN()
        self.page_hinkley = PageHinkley()
        self.ddm = DDM()

    def update(self, error):
        # Update ADWIN
        self.adwin.update(error)

        # Update Page-Hinkley
        self.page_hinkley.update(error)

        # Update DDM
        self.ddm.update(error)

        return {
            "ADWIN": self.adwin.drift_detected,
            "Page_Hinkley": self.page_hinkley.drift_detected,
            "DDM": self.ddm.drift
        }


if __name__ == "__main__":

    detectors = DriftDetectors()

    print("Testing DriftGuard Detection Algorithms")
    print("----------------------------------------")

    # Simulated error stream:
    # Lower error initially, higher error later.
    errors = [0] * 100 + [1] * 100

    for i, error in enumerate(errors):

        results = detectors.update(error)

        if any(results.values()):
            print(
                f"Detection signal at record {i}: {results}"
            )

    print("\nDetector testing completed!")

