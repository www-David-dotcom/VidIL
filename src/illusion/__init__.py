"""Hidden-Motion Video Illusions.

Two functions, both pretrained and used training-free:
  S (silhouette.py): source video -> temporally-coherent blurred silhouettes (SAM 2 + low-pass).
  G (generate.py):   silhouettes + prompt + temperature -> illusion video (AnimateDiff-ControlNet).

video_io.py handles fps/resolution preservation; cli.py wires S -> G -> resample -> write.
"""
