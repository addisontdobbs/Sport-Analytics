def get_center_of_bbox(bbox):
    """
    Get the center of a bounding box.

    Args:
        bbox (list): A list containing the coordinates of the bounding box in the format [x1, y1, x2, y2].

    Returns:
        tuple: A tuple containing the x and y coordinates of the center of the bounding box.
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return (int(center_x), int(center_y))

def get_bbox_width(bbox):
    return bbox[2] - bbox[0]


def measure_distance(p1, p2):
    """
    Measure the Euclidean distance between two points.
        p1 (tuple): A tuple containing the x and y coordinates of the first point.
        p2 (tuple): A tuple containing the x and y coordinates of the second point.
    Returns:
        float: The Euclidean distance between the two points.
    """
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5

def measure_xy_distance(p1, p2):
    """
    Measure the distance in x and y directions between two points.
        p1 (tuple): A tuple containing the x and y coordinates of the first point.
        p2 (tuple): A tuple containing the x and y coordinates of the second point.
    Returns:
        tuple: A tuple containing the distance in x and y directions between the two points.
    """
    return (p1[0] - p2[0], p2[1] - p1[1])

def get_foot_position(bbox):
    """
    Get the foot position of a player based on the bounding box.

    Args:
        bbox (list): A list containing the coordinates of the bounding box in the format [x1, y1, x2, y2].

    Returns:
        tuple: A tuple containing the x and y coordinates of the foot position.
    """
    x1, y1, x2, y2 = bbox
    return (int((x1 + x2) / 2), int(y2))