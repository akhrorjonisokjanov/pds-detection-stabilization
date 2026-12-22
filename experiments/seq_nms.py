"""
seq_nms: Seq-NMS, offline and online variants.

Han et al., "Seq-NMS for Video Object Detection", arXiv:1602.08465, Section 2.1:
  1. Sequence selection: link boxes in adjacent frames with IoU > 0.5 and find the sequence with the
     highest total score by dynamic programming.
  2. Re-scoring: give every box of the sequence its average (or maximum) score.
  3. Suppression: remove the sequence's boxes and suppress boxes of the same frames that overlap them
     above the suppression IoU.
  Repeat until no sequence is left.

offline: the original method on a whole window, which uses future frames.
online:  a causal variant that uses past frames only.

Seq-NMS rescores existing detections and never creates a box, so it is given detections down to a low
confidence threshold.
"""

import numpy as np


def iou_matrix_vec(boxes_a, boxes_b):
    """벡터화된 IoU 행렬. boxes: [(x1,y1,x2,y2), ...]"""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / np.maximum(union, 1e-9), 0.0)


def seq_nms_offline(frames, link_thres=0.5, suppress_thres=0.3,
                    rescore='avg', max_iters=None):
    """
    원논문 그대로의 오프라인 Seq-NMS.

    frames: [[(score, x1,y1,x2,y2), ...], ...]  프레임 순서대로
    returns: 같은 구조, 점수가 재할당되고 일부 박스가 억제된 결과

    주의: 전체 클립을 입력으로 받으므로 미래 프레임을 사용한다 (인과적이지 않음).
    """
    T = len(frames)
    # 각 프레임의 박스/점수/생존 여부
    boxes = [[list(d[1:5]) for d in f] for f in frames]
    scores = [np.array([d[0] for d in f], dtype=np.float64) for f in frames]
    alive = [np.ones(len(f), dtype=bool) for f in frames]
    out_scores = [np.zeros(len(f), dtype=np.float64) for f in frames]
    selected = [np.zeros(len(f), dtype=bool) for f in frames]

    # 인접 프레임 간 IoU 행렬을 미리 계산 (반복마다 재계산 방지)
    link_ok = []
    for t in range(T - 1):
        if len(boxes[t]) == 0 or len(boxes[t + 1]) == 0:
            link_ok.append(np.zeros((len(boxes[t]), len(boxes[t + 1])), dtype=bool))
        else:
            link_ok.append(iou_matrix_vec(boxes[t], boxes[t + 1]) > link_thres)

    # 같은 프레임 내 suppression용 IoU
    self_iou = [iou_matrix_vec(b, b) if len(b) > 0 else np.zeros((0, 0)) for b in boxes]

    it = 0
    while True:
        it += 1
        if max_iters is not None and it > max_iters:
            break

        # ---- Step 1: Sequence Selection (DP) ----
        # best[t][i] = 프레임 t의 박스 i 에서 끝나는 최대 점수합
        NEG = -np.inf
        best = []
        prev = []
        for t in range(T):
            n = len(boxes[t])
            cur = np.where(alive[t], scores[t], NEG).astype(np.float64)
            p = -np.ones(n, dtype=np.int64)
            if t > 0 and n > 0 and len(boxes[t - 1]) > 0:
                # 이전 프레임에서 연결 가능한 것 중 최대
                prev_best = best[t - 1]                      # (n_prev,)
                mask = link_ok[t - 1]                        # (n_prev, n_cur)
                cand = np.where(mask, prev_best[:, None], NEG)
                if cand.size > 0:
                    idx = np.argmax(cand, axis=0)
                    val = cand[idx, np.arange(n)]
                    improve = (val > NEG) & alive[t]
                    cur = np.where(improve, np.where(alive[t], scores[t], NEG) + val, cur)
                    p = np.where(improve, idx, -1)
            best.append(cur)
            prev.append(p)

        # 전체에서 최대값 위치 찾기
        best_val, best_t, best_i = NEG, -1, -1
        for t in range(T):
            if len(best[t]) == 0:
                continue
            i = int(np.argmax(best[t]))
            if best[t][i] > best_val:
                best_val, best_t, best_i = float(best[t][i]), t, i

        if best_t < 0 or best_val <= NEG or not np.isfinite(best_val):
            break

        # 역추적으로 시퀀스 복원
        seq = []
        t, i = best_t, best_i
        while t >= 0 and i >= 0:
            seq.append((t, i))
            i = int(prev[t][i])
            t -= 1
            if t < 0 or i < 0:
                break
        seq.reverse()

        if not seq:
            break

        # ---- Step 2: Re-scoring ----
        seq_scores = np.array([scores[t][i] for t, i in seq])
        new_score = float(seq_scores.mean()) if rescore == 'avg' else float(seq_scores.max())

        for t, i in seq:
            out_scores[t][i] = new_score
            selected[t][i] = True

        # ---- Step 3: Suppression ----
        for t, i in seq:
            alive[t][i] = False                       # 시퀀스 박스는 후보에서 제거
            if self_iou[t].size > 0:
                sup = self_iou[t][i] > suppress_thres
                sup[i] = False
                alive[t][sup] = False                 # 같은 프레임 겹치는 박스 억제

    # 선택된 박스만 반환
    result = []
    for t in range(T):
        frame_out = []
        for i in range(len(boxes[t])):
            if selected[t][i]:
                frame_out.append((out_scores[t][i], *boxes[t][i]))
        result.append(frame_out)
    return result


class SeqNMSOnline:
    """
    인과적(online) Seq-NMS 변형.

    원논문과의 차이:
      - 전체 클립 DP 대신, 매 프레임 기존 시퀀스에 그리디하게 연결
      - 재점수화는 과거 점수들의 running average (미래 미사용)
      - 따라서 제안 방법과 동일하게 실시간 적용 가능 -> 공정 비교용

    Seq-NMS와 동일하게 새 박스를 만들지는 않는다 (재점수화 + 억제만).
    """

    def __init__(self, link_thres=0.5, suppress_thres=0.3, rescore='avg', max_gap=0):
        self.link_thres = link_thres
        self.suppress_thres = suppress_thres
        self.rescore = rescore
        self.max_gap = max_gap          # 0이면 연속 프레임만 연결 (원논문과 동일)
        self.tracks = []                # [{'box':..., 'scores':[...], 'gap':int}]

    def reset(self):
        self.tracks = []

    def update(self, detections):
        """detections: [(score, x1,y1,x2,y2), ...] -> 재점수화된 같은 형식"""
        if not detections:
            for tr in self.tracks:
                tr['gap'] += 1
            self.tracks = [tr for tr in self.tracks if tr['gap'] <= self.max_gap]
            return []

        det_boxes = [list(d[1:5]) for d in detections]
        det_scores = np.array([d[0] for d in detections], dtype=np.float64)

        # ---- 기존 시퀀스와 연결 ----
        matched_det = {}
        if self.tracks:
            m = iou_matrix_vec([tr['box'] for tr in self.tracks], det_boxes)
            # 그리디: 높은 IoU부터 1:1 매칭
            order = np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0]
            used_tr, used_det = set(), set()
            for r, c in order:
                r, c = int(r), int(c)
                if m[r, c] <= self.link_thres:
                    break
                if r in used_tr or c in used_det:
                    continue
                used_tr.add(r); used_det.add(c)
                matched_det[c] = r

        new_tracks = []
        out = []
        assigned_tr = set()

        for c in range(len(detections)):
            if c in matched_det:
                r = matched_det[c]
                tr = self.tracks[r]
                tr['scores'].append(float(det_scores[c]))
                tr['box'] = det_boxes[c]
                tr['gap'] = 0
                assigned_tr.add(r)
            else:
                tr = {'box': det_boxes[c], 'scores': [float(det_scores[c])], 'gap': 0}
            # 과거 점수만으로 재점수화 (인과적)
            s = np.array(tr['scores'])
            new_s = float(s.mean()) if self.rescore == 'avg' else float(s.max())
            out.append((new_s, *det_boxes[c]))
            new_tracks.append(tr)

        # 매칭 안 된 기존 시퀀스는 gap 증가 후 유지/폐기
        for r, tr in enumerate(self.tracks):
            if r not in assigned_tr:
                tr['gap'] += 1
                if tr['gap'] <= self.max_gap:
                    new_tracks.append(tr)

        self.tracks = new_tracks

        # ---- 같은 프레임 내 suppression (원논문 Step 3) ----
        if len(out) > 1:
            boxes_only = [list(o[1:5]) for o in out]
            scores_only = np.array([o[0] for o in out])
            m = iou_matrix_vec(boxes_only, boxes_only)
            keep = np.ones(len(out), dtype=bool)
            for i in np.argsort(-scores_only):
                if not keep[i]:
                    continue
                sup = (m[i] > self.suppress_thres)
                sup[i] = False
                keep[sup] = False
            out = [out[i] for i in range(len(out)) if keep[i]]

        return out
