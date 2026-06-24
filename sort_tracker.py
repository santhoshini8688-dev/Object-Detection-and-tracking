import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(bb_test, bb_gt):
    """
    Computes Intersection over Union (IoU) between two bounding boxes.
    Bounding boxes are represented as [x1, y1, x2, y2].
    """
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    
    area_test = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
    area_gt = (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1])
    union = area_test + area_gt - wh
    
    if union <= 0.0:
        return 0.0
    return wh / union

class KalmanBoxTracker:
    """
    This class represents the internal state of individual tracked objects observed as bounding boxes.
    """
    count = 0

    def __init__(self, bbox):
        """
        Initializes a tracker using initial bounding box.
        """
        # Bounding box coordinates: [x1, y1, x2, y2]
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        
        # State vector x: [u, v, s, r, u_dot, v_dot, s_dot]^T
        # u: x-center, v: y-center, s: scale (area), r: aspect ratio
        self.x = np.zeros((7, 1))
        u, v, s, r = self.bbox_to_z(bbox)
        self.x[0:4] = u, v, s, r
        
        # State covariance P (uncertainty)
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 1000.0, 1000.0, 1000.0])
        
        # Transition matrix F (constant velocity model)
        self.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement matrix H (we only measure u, v, s, r)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        # Measurement noise covariance R
        self.R = np.diag([1.0, 1.0, 10.0, 10.0])
        
        # Process noise covariance Q
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001])
        
        self.time_since_update = 0
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.last_bbox = bbox
        self.class_id = None
        self.confidence = 0.0

    def update(self, bbox, class_id=None, confidence=0.0):
        """
        Updates the state vector with a new bounding box measurement.
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        
        if class_id is not None:
            self.class_id = class_id
        self.confidence = confidence
        
        # Measurement vector z
        z = self.bbox_to_z(bbox)
        
        # Kalman gain & Update
        y = z - np.dot(self.H, self.x)
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + self.R
        K = np.dot(self.P, np.dot(self.H.T, np.linalg.inv(S)))
        self.x = self.x + np.dot(K, y)
        self.P = self.P - np.dot(K, np.dot(self.H, self.P))
        
        self.last_bbox = self.get_state()
        return self.last_bbox

    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate.
        """
        if (self.x[6] + self.x[2] <= 0):
            self.x[6] = 0.0
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(self.F, np.dot(self.P, self.F.T)) + self.Q
        
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        
        self.history.append(self.get_state())
        return self.history[-1]

    def get_state(self):
        """
        Returns the current bounding box estimate in [x1, y1, x2, y2] format.
        """
        return self.z_to_bbox(self.x[0:4])

    @staticmethod
    def bbox_to_z(bbox):
        """
        Converts bbox [x1, y1, x2, y2] to measurement vector [u, v, s, r]^T.
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w/2.0
        y = bbox[1] + h/2.0
        s = w * h
        r = w / float(h) if h > 0 else 0
        return np.array([[x], [y], [s], [r]])

    @staticmethod
    def z_to_bbox(z):
        """
        Converts measurement vector [u, v, s, r]^T to bounding box [x1, y1, x2, y2].
        """
        u, v, s, r = z[0, 0], z[1, 0], z[2, 0], z[3, 0]
        w = np.sqrt(s * r)
        h = s / w if w > 0 else 0
        x1 = u - w/2.0
        y1 = v - h/2.0
        x2 = u + w/2.0
        y2 = v + h/2.0
        return np.array([x1, y1, x2, y2])


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Associates detections to trackers using the Hungarian algorithm based on IoU distance.
    Returns:
      - matched_indices: (N, 2) array of [detection_idx, tracker_idx]
      - unmatched_detections: 1D array of detection indices not matched
      - unmatched_trackers: 1D array of tracker indices not matched
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
    
    iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            iou_matrix[d, t] = iou(det[0:4], trk[0:4])
            
    # linear_sum_assignment solves minimum cost. Cost = -IoU
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    
    matched_indices = []
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] < iou_threshold:
            pass
        else:
            matched_indices.append([r, c])
            
    matched_indices = np.array(matched_indices)
    if len(matched_indices) == 0:
        matched_indices = np.empty((0, 2), dtype=int)
        
    unmatched_detections = []
    for d in range(len(detections)):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)
            
    unmatched_trackers = []
    for t in range(len(trackers)):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)
            
    return matched_indices, np.array(unmatched_detections), np.array(unmatched_trackers)


class SortTracker:
    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets):
        """
        Updates the tracker list with new detections.
        dets: 2D numpy array of detections in format [[x1, y1, x2, y2, confidence, class_id], ...]
        Returns:
          - A 2D numpy array of active track locations and IDs: [[x1, y1, x2, y2, track_id, class_id, confidence], ...]
        """
        self.frame_count += 1
        
        # Predict locations for existing trackers
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.delete(trks, to_del, axis=0)
        self.trackers = [self.trackers[i] for i in range(len(self.trackers)) if i not in to_del]
        
        # Associate detections to trackers
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(dets, trks, self.iou_threshold)
        
        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(
                dets[m[0], 0:4], 
                class_id=int(dets[m[0], 5]), 
                confidence=dets[m[0], 4]
            )
            
        # Initialize new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, 0:4])
            trk.class_id = int(dets[i, 5])
            trk.confidence = dets[i, 4]
            self.trackers.append(trk)
            
        # Retrieve active tracks
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                # We return track ID as trk.id + 1 (1-based ID)
                ret.append(np.concatenate((d, [trk.id + 1, trk.class_id, trk.confidence])).reshape(1, -1))
            
            # Remove expired tracks
            if trk.time_since_update > self.max_age:
                self.trackers.remove(trk)
                
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 7))
