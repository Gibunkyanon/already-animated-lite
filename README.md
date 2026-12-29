# Already Animated Lite

A Blender add-on with one command: **Scale, Keep Animation**, in the Apply menu (Ctrl A).

Blender's own Apply Scale changes the shape and leaves the keys as they were, so an animated object or rig moves differently afterwards. This command corrects the keys at the same time. The scale ends at 1, 1, 1 and the animation looks the same.

It notes where the model's points are on each frame, makes the change and looks again. If any point moved more than 0.5 mm, everything is put back and the message says why.

Tested on Blender 5.2 LTS on a Mac. It needs Blender 5.0 or newer.

## Report a problem

Open an issue on this page. Please include your Blender version, the message the add-on gave, and a small .blend file if you can share one.

## Licence

GPL 3.0 or later. The code was written with an AI model (Claude).
