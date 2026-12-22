
import numpy as np


class HybridDriftDetector:

    def __init__(
        self,
        calibration_size=100,
        persistence_window=5,
        persistence_required=2,
        warning_threshold=0.20,
        minimum_threshold=0.25,
        maximum_threshold=0.85,
        learning_rate=0.02
    ):

        # --------------------------------
        # DETECTOR CONFIGURATION
        # --------------------------------

        self.detector_names = [
            "ADWIN",
            "Page_Hinkley",
            "DDM"
        ]

        # Equal initial weights
        self.weights = {
            name: 1 / 3
            for name in self.detector_names
        }

        self.learning_rate = learning_rate

        # --------------------------------
        # THRESHOLD CONFIGURATION
        # --------------------------------

        self.calibration_size = calibration_size

        self.calibration_scores = []

        self.threshold = None

        self.minimum_threshold = minimum_threshold
        self.maximum_threshold = maximum_threshold

        self.warning_threshold = warning_threshold

        # --------------------------------
        # PERSISTENCE CONFIGURATION
        # --------------------------------

        self.persistence_window = persistence_window

        self.persistence_required = persistence_required

        self.recent_scores = []

        # --------------------------------
        # DETECTOR RELIABILITY
        # --------------------------------

        self.detector_activity = {
            name: 0
            for name in self.detector_names
        }

        # --------------------------------
        # STATISTICS
        # --------------------------------

        self.total_alerts = 0

        self.total_updates = 0

        self.last_alert_reason = "None"

    # ====================================
    # CALCULATE HYBRID SCORE
    # ====================================

    def calculate_score(self, signals):

        score = 0.0

        for name in self.detector_names:

            signal = bool(signals.get(name, False))

            score += (
                self.weights[name] * int(signal)
            )

        return score

    # ====================================
    # UPDATE DETECTOR ACTIVITY
    # ====================================

    def update_activity(self, signals):

        for name in self.detector_names:

            if bool(signals.get(name, False)):

                self.detector_activity[name] += 1

    # ====================================
    # CALIBRATE DYNAMIC THRESHOLD
    # ====================================

    def calibrate_threshold(self):

        values = np.asarray(
            self.calibration_scores,
            dtype=float
        )

        median = np.median(values)

        mad = np.median(
            np.abs(values - median)
        )

        robust_threshold = (
            median + 3.0 * 1.4826 * mad
        )

        self.threshold = float(
            np.clip(
                robust_threshold,
                self.minimum_threshold,
                self.maximum_threshold
            )
        )

    # ====================================
    # UPDATE DETECTOR WEIGHTS
    # ====================================

    def update_weights(self, signals):

        active_detectors = [
            name
            for name in self.detector_names
            if bool(signals.get(name, False))
        ]

        # No weight change when every detector is silent.
        if len(active_detectors) == 0:

            return

        self.total_updates += 1

        # Reward active detectors modestly.
        # This is an activity-based heuristic,
        # not a measure of detector correctness.

        for name in self.detector_names:

            if name in active_detectors:

                self.weights[name] *= (
                    1 + self.learning_rate
                )

            else:

                self.weights[name] *= (
                    1 - self.learning_rate
                )

        # Normalize weights.
        total_weight = sum(
            self.weights.values()
        )

        if total_weight > 0:

            for name in self.detector_names:

                self.weights[name] /= total_weight

    # ====================================
    # DETERMINE PERSISTENCE
    # ====================================

    def check_persistence(self):

        persistence_count = sum(
            score >= self.warning_threshold
            for score in self.recent_scores
        )

        return persistence_count

    # ====================================
    # MAIN UPDATE FUNCTION
    # ====================================

    def update(self, signals):

        # Step 1: Calculate score using
        # weights available before this update.

        score = self.calculate_score(signals)

        # Step 2: Calibration
        # Use initial observations only.

        calibrated_now = False

        if self.threshold is None:

            self.calibration_scores.append(score)

            if (
                len(self.calibration_scores)
                >= self.calibration_size
            ):

                self.calibrate_threshold()

                calibrated_now = True

        # Step 3: Update score history.

        self.recent_scores.append(score)

        if len(self.recent_scores) > self.persistence_window:

            self.recent_scores.pop(0)

        # Step 4: Check persistence.

        persistence_count = self.check_persistence()

        # Step 5: Determine detection status.

        drift_detected = False

        warning_detected = False

        alert_reason = "No alert"

        if self.threshold is not None and not calibrated_now:

            weighted_alert = (
                score >= self.threshold
            )

            persistent_alert = (
                persistence_count
                >= self.persistence_required
            )

            warning_detected = (
                score >= self.warning_threshold
            )

            if weighted_alert and persistent_alert:

                drift_detected = True

                alert_reason = "Weighted and persistent alert"

            elif weighted_alert:

                drift_detected = True

                alert_reason = "Weighted score threshold crossed"

            elif persistent_alert:

                drift_detected = True

                alert_reason = "Persistent detector activity"

            elif warning_detected:

                alert_reason = "Warning: detector activity"

        # Step 6: Update detector activity.

        self.update_activity(signals)

        # Step 7: Update weights after scoring.

        self.update_weights(signals)

        # Step 8: Record alert statistics.

        if drift_detected:

            self.total_alerts += 1

        self.last_alert_reason = alert_reason

        # Step 9: Return detailed output.

        return {

            "hybrid_score": round(score, 4),

            "threshold": (
                round(self.threshold, 4)
                if self.threshold is not None
                else None
            ),

            "drift_detected": drift_detected,

            "warning_detected": warning_detected,

            "alert_reason": alert_reason,

            "persistence_count": persistence_count,

            "weights": {
                name: round(weight, 4)
                for name, weight in self.weights.items()
            },

            "detector_activity": self.detector_activity.copy(),

            "total_alerts": self.total_alerts,

            "calibrated": self.threshold is not None

        }
