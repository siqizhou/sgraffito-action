"""The colour of the motion capture spheres, learned from the recording itself.

The spheres are the only cue the camera has for the mocap body: small discs of one colour. Nobody has to
say which colour: it is the most common colour among small, uniform, isolated discs near the tool
(`learn_colour`), then measured again from the pixels inside the discs once they are found (`refine_colour`).
The model is one mean colour and its spread (a Gaussian in RGB).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

SENSOR_FLOOR = 4.0       # variance added to the first model: 2 grey levels of sensor noise, squared
MODE_STARTS = 200        # candidates from which the most common colour is searched
MODE_STEPS = 20          # mean-shift steps per start; it settles in under 10
REFINE_ROUNDS = 10       # rounds of "keep the pixels within 3 sigma, measure again"; settles in under 5
REFINE_MIN_PX = 50       # with fewer pixels than this a colour spread is not measurable
UNTRIM = 1.25            # a 3D Gaussian cut at 3 sigma has 0.8 of its variance left: 1 / 0.8


@dataclass
class SphereColour:
    """Mean and spread of the sphere colour in RGB (0-255)."""
    mean: np.ndarray             # (3,)
    covariance: np.ndarray       # (3, 3)
    members: int                 # samples it was measured from
    candidates: int              # samples offered

    def likeness(self, rgb: np.ndarray) -> np.ndarray:
        """How sphere-coloured each pixel of `rgb` (..., 3) is, 0-1: 1 at the mean colour, 0.6 at 2 sigma."""
        difference = rgb.astype(np.float32) - self.mean.astype(np.float32)
        inverse = np.linalg.inv(self.covariance).astype(np.float32)
        return np.exp(-0.125 * np.einsum("...i,ij,...j->...", difference, inverse, difference))


def learn_colour(colours: np.ndarray) -> SphereColour:
    """The most common colour among candidate discs, `colours` (N, 3), and its spread.

    Mean shift: from a start colour, move to the average of the colours around it until it stops; the stop
    point with the most neighbours wins. "Around" is the data's own scale: the median distance to the
    sqrt(N)-th nearest neighbour. Members are the candidates within two of those distances."""
    colours = np.asarray(colours, float)
    reach = float(np.median(cKDTree(colours).query(colours, k=int(np.sqrt(len(colours))) + 1)[0][:, -1]))
    best_count, best = 0, None
    for mode in colours[:: max(1, len(colours) // MODE_STARTS)].copy():
        for _ in range(MODE_STEPS):
            weight = np.exp(-0.5 * ((colours - mode) ** 2).sum(1) / reach ** 2)
            mode = (weight[:, None] * colours).sum(0) / weight.sum()
        count = (np.linalg.norm(colours - mode, axis=1) < 2 * reach).sum()
        if count > best_count:
            best_count, best = count, mode
    members = np.linalg.norm(colours - best, axis=1) < 2 * reach
    return SphereColour(best, np.cov(colours[members].T) + np.eye(3) * SENSOR_FLOOR, int(members.sum()), len(colours))


def refine_colour(pixels: np.ndarray, first: SphereColour) -> SphereColour:
    """The colour measured again from `pixels` (N, 3) taken inside the discs where the spheres are now known
    to be. Starts from `first` with twice its spread; pixels further than 3 sigma (an arm of the tool in
    front of a sphere, background) drop out, and mean and spread are measured from the rest, repeatedly."""
    pixels = np.asarray(pixels, float)
    mean, covariance = first.mean.copy(), first.covariance * 4.0
    for _ in range(REFINE_ROUNDS):
        difference = pixels - mean
        members = np.einsum("ni,ij,nj->n", difference, np.linalg.inv(covariance), difference) < 9.0
        if members.sum() < REFINE_MIN_PX:
            return first
        mean = pixels[members].mean(0)
        covariance = np.cov(pixels[members].T) * UNTRIM + np.eye(3)           # + 1 grey level of sensor noise, squared
    return SphereColour(mean, covariance, int(members.sum()), len(pixels))


def disc_filter(likeness: np.ndarray, radius_px: float) -> np.ndarray:
    """How much each pixel of a `likeness` map (H, W) looks like the centre of an isolated sphere-coloured
    disc of radius `radius_px`: the mean likeness inside the disc minus the mean in a ring around it
    (1.1 to 1.4 radii: clear of the disc's blurred edge, and of the other spheres). 1 = ideal, 0 = flat."""
    half = int(np.ceil(radius_px + 4))
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    distance = np.hypot(x, y)
    disc = np.clip(radius_px - distance + 0.5, 0, 1).astype(np.float32)
    ring = (np.clip(radius_px * 1.4 - distance + 0.5, 0, 1)
            - np.clip(radius_px * 1.1 - distance + 0.5, 0, 1)).clip(0, 1).astype(np.float32)
    return (cv2.filter2D(likeness, -1, disc / disc.sum(), borderType=cv2.BORDER_CONSTANT)
            - cv2.filter2D(likeness, -1, ring / ring.sum(), borderType=cv2.BORDER_CONSTANT))
