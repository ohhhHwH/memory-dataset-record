"""Describe background motion in a short front-camera clip, offline only."""


def estimate_motion(frames, action):
    """Consume ordered (monotonic_ns, gray_uint8) pairs. Positive x/y are right/down.

    reliable describes the image measurement. consistent compares only a clear
    horizontal shift with a commanded turn. Neither field verifies body motion.
    """
    result = dict(reliable=False, consistent=None, dx_px=None, dy_px=None,
                  frames=len(frames), inliers=0, observed="观测不足", explanation="")

    def insufficient(reason):
        return {**result, "explanation": reason}

    try:
        import cv2
        import numpy as np
    except ImportError:
        return insufficient("缺少 OpenCV 或 NumPy")

    if len(frames) < 3:
        return insufficient("至少需要三帧前视图像")
    previous = -1
    for stamp, image in frames:
        if type(stamp) is not int or stamp <= previous:
            return insufficient("帧时间必须严格递增")
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 2
                or min(image.shape) < 48 or image.shape != frames[0][1].shape):
            return insufficient("需要尺寸一致的单通道 uint8 图像")
        previous = stamp

    first = frames[0][1]
    h, w = first.shape
    mask = np.zeros_like(first)
    margin_y, margin_x = h // 12, w // 12
    mask[margin_y:-margin_y, margin_x:-margin_x] = 255
    try:
        start = cv2.goodFeaturesToTrack(first, maxCorners=300, qualityLevel=0.01,
                                        minDistance=max(5, w / 60), mask=mask)
        if start is None or len(start) < 20:
            return insufficient("首帧可追踪的角点过少")
        total = len(start)
        points = start
        prev = first
        # Keep original point identities through the clip. Reject tracks that
        # fail to return to their starting pixel on any adjacent pair.
        for _, image in frames[1:]:
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, image, points, None)
            back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(image, prev, nxt, None)
            valid = (ok.ravel() & reverse_ok.ravel()).astype(bool)
            valid &= np.linalg.norm((back - points).reshape(-1, 2), axis=1) <= 1.5
            valid &= (nxt[:, 0, 0] >= 0) & (nxt[:, 0, 0] < w)
            valid &= (nxt[:, 0, 1] >= 0) & (nxt[:, 0, 1] < h)
            start, points, prev = start[valid], nxt[valid], image
            if len(points) < 20:
                return insufficient("通过正反向跟踪校验的角点过少")

        transform, accepted = cv2.estimateAffinePartial2D(
            start, points, method=cv2.RANSAC, ransacReprojThreshold=max(2, w * 0.006))
        if transform is None or not np.isfinite(transform).all():
            return insufficient("无法估计稳定的背景变换")
    except cv2.error:
        return insufficient("OpenCV 无法跟踪该片段")

    keep = accepted.ravel().astype(bool)
    n = int(keep.sum())
    result["inliers"] = n
    result["method"] = "affine_ransac"
    if n < max(20, total * 0.2, len(points) * 0.6):
        # Wide-angle yaw moves edge pixels less than center pixels. Require
        # independent agreement across tiles rather than relaxing RANSAC.
        motion = (points-start)[:, 0, :]
        grid = np.floor(start[:, 0, :] * 3 / (w, h)).astype(int)
        regions = [motion[(grid[:, 0] + 3*grid[:, 1]) == i] for i in range(9)]
        votes = np.array([np.median(p, axis=0) for p in regions if len(p) >= 5])
        if len(votes) < 6 or len(points) < max(60, .5*total):
            return insufficient("背景运动一致的角点比例过低")
        dx, dy = np.median(votes, axis=0)
        threshold = max(4, w*.01)
        signed = np.sign(dx) * motion[:, 0]
        agreeing = (signed > threshold) & (signed > 1.5*np.abs(motion[:, 1]))
        if (np.mean(agreeing) < .9 or
                not np.all(np.sign(dx)*votes[:, 0] > np.maximum(threshold, 1.5*np.abs(votes[:, 1])))):
            return insufficient("分区光流未确认一致的水平移动")
        result.update(method="grid_flow", regions=len(votes), tracks=len(points),
                      inliers=int(agreeing.sum()), reliable=True,
                      dx_px=round(float(dx), 2), dy_px=round(float(dy), 2))
        return _direction(result, action, dx)
    # A textured object moving in an otherwise blank view is not a global pan.
    for coords in (start[keep, 0], points[keep, 0]):
        cells = np.floor(coords * 3 / (w, h)).astype(int)
        if len(np.unique(cells, axis=0)) < 5:
            return insufficient("角点集中在局部区域，无法区分前景和背景运动")

    center = np.array([w / 2, h / 2])
    dx, dy = transform[:, :2] @ center + transform[:, 2] - center
    result.update(reliable=True, dx_px=round(float(dx), 2), dy_px=round(float(dy), 2))
    shifts = points[keep, 0, 0] - start[keep, 0, 0]
    if abs(dx) < max(3, w * 0.008, 1.25 * abs(dy)) or np.mean(shifts * dx > 0) < 0.75:
        return {**result, "observed": "未见明确的整体水平偏移",
                "explanation": "水平偏移小、方向分散或垂直运动占主导，无法判断转向"}
    return _direction(result, action, dx)


def _direction(result, action, dx):
    result["observed"] = "画面整体向右" if dx > 0 else "画面整体向左"
    if action in ("turn-left", "turn-right"):
        result["consistent"] = bool((dx > 0) == (action == "turn-left"))
        expected = "左转时画面通常向右移动" if action == "turn-left" else "右转时画面通常向左移动"
        match = "一致" if result["consistent"] else "相反"
        result["explanation"] = f"{expected}，本次观测与预期方向{match}"
    else:
        result["explanation"] = "仅凭单目画面的水平偏移无法确认平移方向或距离"
    return result
