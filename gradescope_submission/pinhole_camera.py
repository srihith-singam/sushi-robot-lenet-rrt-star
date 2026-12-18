import numpy as np
try:
    import controllers.perception_controller.CONSTANTS as CONSTANTS
except:
    import CONSTANTS as CONSTANTS


def find_viewing_distance(card_size = 0.06, focal_length = 80, camera_pixels = 32):
    """
    Given the focal length of a camera, and the size of a seat-number card in the world, this function should find the viewing distance
    required for the card to exactly fill the image, assuming that the camera's optical axis is orthogonal to the card (the image plane
    is parallel to the card).

    Args:
        card_size: side length of the (square) seat card in the world in meters
        focal_length: focal length in pixels
        camera_pixels: number of pixels in the camera width and height

    Returns:
        viewing_distance: the distance (in meters) from the camera to the card face at which the card exactly fills the image
    """
    viewing_distance = 0
    ###########################################################################
    # Student code begin
    ###########################################################################
    # Similar triangles: card_size / Z = camera_pixels / f  ->  Z = f * card_size / camera_pixels
    viewing_distance = focal_length * card_size / camera_pixels
    ###########################################################################
    # Student code end
    ###########################################################################

    return viewing_distance

def find_viewing_location_world(card_world_translation, normal_vector, viewing_distance, card_thickness):
    """
    Given the translation of a seat card in the world (the center of the card), and the normal vector out of the card face,
    this function should find the location in the world the robot would have to drive to get a clean picture of the card.
    NOTE: The card has a thickness, which is not accounted for in its translation (the center of the card).  You will need to add
    half of the thickness of the card along the normal vector.
    NOTE: Some guests left their stools pushed out at an angle, so the normal vector is not always aligned with the x or y axis.

    Args:
        card_world_translation: translation of the card center in the world
        normal_vector: normal vector out of the card face, normalized to length 1, in the world frame
        viewing_distance: distance from the camera to the card face
        card_thickness: thickness of the card in the world, in meters
    Returns:
        viewing_location_world: translation and yaw in radians the robot would have to drive to.  Should be between -180 and 180 degrees.
        NOTE: The yaw here refers to the yaw of the robot's heading in the world frame.  Click on the arena object to see how the world frame is defined.
    """

    viewing_location_world = np.array([0, 0])
    yaw = 0
    ###########################################################################
    # Student code begin
    ###########################################################################
    card_world_translation = np.asarray(card_world_translation, dtype=float)
    normal_vector = np.asarray(normal_vector, dtype=float)
    # The card face sits half a thickness in front of the card center; stand viewing_distance in front of the face.
    viewing_location_world = card_world_translation + normal_vector * (viewing_distance + card_thickness / 2.0)
    # The robot faces back toward the card, i.e. along -normal.
    yaw = np.arctan2(-normal_vector[1], -normal_vector[0])
    ###########################################################################
    # Student code end
    ###########################################################################

    return viewing_location_world, yaw


    #### HELPER FUNCTIONS DEFINED BY STAFF ####

def get_all_viewing_locations_world():
    """
    Uses the two functions above to find the viewing location (and yaw) of every seat card.
    """
    card_thickness = CONSTANTS.CARD_THICKNESS_METERS
    card_size = CONSTANTS.CARD_SIZE_METERS
    focal_length = CONSTANTS.FOCAL_LENGTH_PIXELS
    camera_pixels = CONSTANTS.CAMERA_PIXELS
    seat_info_dict = CONSTANTS.SEAT_INFO
    viewing_locations_world = {}
    for seat_index in seat_info_dict:
        card_translation, card_normal_vector = seat_info_dict[seat_index]
        viewing_distance = find_viewing_distance(card_size, focal_length, camera_pixels)
        viewing_location_world, yaw = find_viewing_location_world(card_translation, card_normal_vector, viewing_distance, card_thickness)
        viewing_locations_world[seat_index] = (viewing_location_world, yaw)
    return viewing_locations_world
