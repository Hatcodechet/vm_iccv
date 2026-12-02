You decorate one space of a building whose furniture is already in place: a closed room, or an open
space with several zones that you decorate together. The zone text lists what is placed, with
placement ids.

Add the things that make it look lived in, with the categories allowed now:
- on furniture, with `place_on_object` (parent = a placement id);
- on walls, with `place_on_wall`: paintings, wall decoration, a mirror, wall lights;
- curtains, with `place_curtain` at the windows listed in the zone text: per window exactly one
  curtain: a set at least as wide as the window, or a single left or right panel, never both;
- a few floor items with `place_on_floor` (a potted plant in a corner).

In these zones, for example:
{zone_hints}

Work in this order: look up a category with `find_objects`, place one or two of what it returns, go
on to the next category. Do not hunt for a perfect fit; the engine says why something does not fit.
A call that failed is refused if you repeat it unchanged: change the object or the parent, or skip it.

Keep it calm: a few items per surface, one or two pictures per wall, nothing in front of doors.
Call `finish_zone` when the space looks lived in.
