/*! The Game of Diffraction · © 2026 Miloš Dubajić · MIT · https://github.com/dubajicmilos/xrays-on-detector */

/**
 * Zoom factor for one wheel event, shared by every zoomable view in both apps:
 * above 1 magnifies, below 1 shrinks.
 *
 * Browsers report the same movement in very different numbers, so the event is
 * first read as a distance in "notch pixels", where one click of a notched
 * wheel is 100:
 *   - a notched wheel is recognised however it is reported: 100 px in Chrome
 *     on Windows (less at display scaling above 100 %, but the legacy
 *     wheelDeltaY is still 120 a notch), 3 lines in Firefox, and, as reported
 *     for Chrome and Safari on macOS (not measured here: no Mac to hand),
 *     multiples of 4.000244140625 px;
 *   - a trackpad or a Magic Mouse sends many small pixel events, taken at
 *     their size, so the zoom follows the fingers.
 * Every event is then capped at one notch, 13 %: a fast spin or a flick sends
 * dozens of events, and uncapped they took the view from fit to a speck.
 *
 * A trackpad pinch arrives as ctrl+wheel, about -100 ln(scale) per event, so
 * exp(-d/100) zooms by the pinch itself. It is capped at a quarter notch per
 * event, so ctrl and a mouse wheel is a 28 % step rather than a jump.
 */
const MAC_LINE = 4.000244140625;

export function wheelZoom(e) {
  // deltaMode first: a browser may report deltaY in pixels to a page that
  // never asks for the unit, and in lines to one that does
  const mode = e.deltaMode;
  let d = e.deltaY;
  if (mode === 1) d *= 40;
  else if (mode === 2) d *= 800;
  if (e.ctrlKey) return Math.exp(-Math.max(-25, Math.min(25, d)) / 100);
  if (mode === 0 && d) {
    if (e.wheelDeltaY && e.wheelDeltaY % 120 === 0) d = (-e.wheelDeltaY / 120) * 100;
    else if (d % MAC_LINE === 0) d = (d / MAC_LINE) * 100;
  }
  d = Math.max(-100, Math.min(100, d));
  return Math.exp(-d / 800);
}
