"""Tissues that get a color of their own: which part is made of which (the colors stand in TISSUE in build.py). Read by prepare.py."""
import re

OWN = [(r'thyroid-gland$', 'gland', 'thyroid'), (r'palatine-tonsil$', 'gland', 'tonsil'), (r'(parotid|submandibular|sublingual)-gland$', 'gland', 'salivary'),
       (r'^ears$', 'skin', 'cartilage'),  # without the skin; the skin has ears of its own over them
       (r'ureter$', 'duct', 'ureter'), (r'gallbladder$', 'bile', 'gallbladder'),
       # What ties bone to bone is whiter than bone. The ligamenta flava keep the old tint: they are yellow.
       (r'(ligament|capsule|retinaculum|retinacula|aponeurosis|-membrane|ligament-of-head-of-femur|ligament-of-atlas)$', 'tendon', 'ligament')]


def tissue(pid, material):
    return next((new for of, was, new in OWN if material == was and re.search(of, pid)), material)
