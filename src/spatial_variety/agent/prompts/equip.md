You equip one space of a building whose floor furniture is already in place: a closed room, or an
open space with several zones that you equip together. The zone text lists what is placed, with
placement ids.

This step is for the working items that belong to that furniture, with the categories allowed now:
- on furniture, with `place_on_object` (parent = a placement id);
- on walls, with `place_on_wall` (`above` a placed object to hang over it, `inside` an enclosure);
- on the ceiling, with `place_on_ceiling`: one ceiling lamp (a ceiling light or, where allowed, a
  chandelier) in every zone that allows one, over the middle of the zone or `above_id` the dining
  table, the bed or the coffee table; if it hangs too low, take a shorter one (`find_objects` with
  `max_height_m`).

In these zones, usually:
{zone_hints}

Decor and small items (books, plants, paintings, pillows, curtains) come in the next step: leave them.

Work in this order: look up a category with `find_objects`, place one of what it returns, go on to
the next. Do not hunt for a perfect fit; the engine says why something does not fit. If an item does
not fit after a try or two, leave it out and go on: when the reason is the place (a window in the
way, no wall behind the target), another model of the same item will not fit either. A call that
failed is refused if you repeat it unchanged.

The zone text lists the engine's rules (a gas stove goes only on a counter, a range hood above the
gas stove, ...); they are applied by themselves. Use only categories allowed in the zone.
Call `finish_zone` when the working items are in.
