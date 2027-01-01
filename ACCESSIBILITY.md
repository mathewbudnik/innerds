# Accessibility

We want everybody to be able to use the atlas. The aim is WCAG 2.2, level AA. We do not claim to have reached it: nobody has audited the whole atlas, and nobody who depends on it has tried it yet.

Something in your way? Write to hello@innerds.org or [open an issue](https://github.com/mathewbudnik/innerds/issues).

## What was tested

On December 29, 2026, by script and by looking at pictures of the screen, in Chrome 159 on a Mac:

- The five main tasks on the whole body, in windows of 390 by 844 (phone) and 1440 by 900 (computer): once with single taps, once with the keyboard alone.
- The heart and the body with the Tab key, in windows of 320 by 568, 390 by 844, 844 by 390, 720 by 450 and 1440 by 900: at rest, with a part chosen, with the menu open, pulled apart, and at the start of a quiz.
- The heart and the body in colors like those of a high contrast mode, without 3D graphics, and with less motion (the heart only).
- The other organ pages: only that each opens in a window of 360 by 640 and shows the facts of one part.

A few pages were also opened in WebKit, the engine of Safari: the heart, and the body with one part.

**Not tested:** a screen reader (VoiceOver, TalkBack, NVDA, JAWS), voice control, switch control, Windows, and Firefox. Phones were tested as a simulated iPhone with Safari and as phone-size windows in Chrome.

## What works

- **Keyboard.** All five main tasks can be done with the keyboard alone: find a part, see one system, look underneath a muscle, read the facts, start a quiz. In the windows above, every control that the Tab key reached was in sight and had a visible outline. Only the model itself lies mostly behind the panel of a part in the smallest one. When a button goes away after it is used, the keyboard goes on from the model or from the button that opened the panel.

  | Key | Does |
  |---|---|
  | `/` | search |
  | arrows, `+`, `-` | turn and zoom, once the model has the focus |
  | `H` | hide the chosen part |
  | `A` | show it alone |
  | `U`, or Ctrl or Cmd with `Z` | undo |
  | `0` | reset |
  | `Esc` | back |

- **Single taps.** The same five tasks need no pinch and no drag. There are buttons to turn and zoom.
- **Another way than the picture.** The search finds the parts by name, so nobody has to hit a small shape. The facts are plain text.
- **Large targets.** With a finger, on a phone upright or on its side, buttons, rows and the slider are at least 44 pixels each way. Links inside a text and the links to sources are lower, about 37 to 43 pixels, and the word beside a title, such as "Approximate", is 20.
- **Contrast.** The lowest contrast we measured for text on the panels of the heart and the body is 5.7 to 1. AA asks for 4.5 to 1. Names on the model stand on a dark ground that lets the picture through. In eight views of the heart, the brain, the knee, the skin and the body, the lowest value at the brightest point behind a name was 4.9 to 1.
- **Zoom.** At 200 percent on a computer, and in a window 320 pixels wide, nothing scrolls sideways and no button lies on top of another one that can still be used.
- **Calm motion.** If your system asks for less motion, parts jump to their places and do not glide.
- **Labels.** Controls have names, and the search field is marked as a combobox. A line for screen readers tells what was chosen, hidden, pulled apart or reset, and when the model is ready. The slider gives its place in words, such as "Left ventricle, 5 of 5". How this sounds was not tested.
- **High contrast mode.** The controls take the colors of the system, and what is chosen has a frame. Seen in Chrome's imitation of it, not in Windows itself.
- **Without 3D graphics.** If the browser cannot draw the model, a message says so. The search and the facts of every part still work.
- **When something is missing.** If a file cannot be loaded, or a link asks for a part that does not exist, the page says so.

## What does not work, or not well

- **The quiz by keyboard.** Questions of the kind "Tap the left ventricle" can only be answered by pointing at the model. With the keyboard you can only ask for the answer ("Show me"). Questions with four answers to choose from work, and "Find it" can be turned off when you put a quiz together.
- **The model itself says nothing.** A screen reader hears its name and how to turn it, not its shape or where a part lies next to another.
- **Large zoom in a small window.** At 400 percent the buttons to turn and zoom are away (the keys still work), and the model is tiny. At 200 percent, while the whole body lies apart in its systems, the search and the menu are away until you put it back.
- **A very small phone on its side.** At 568 by 320 the search field shows only a letter or two until you tap it.
- **Text size.** The text follows the zoom of the browser, not a larger standard font set in the browser.
- **Rows on the computer** are 36 pixels high. That is above the 24 that AA asks for and below the 44 we keep for fingers.
- **Colors.** Some views tell arteries, veins and systems apart by color. The names say it too, but colors were not checked for color blindness.
- **No choice of light or dark.** The home page is always light and the viewer always dark, except in a high contrast mode, where the panels take the colors of the system.
- **It needs JavaScript.** Without it, only the home page, the page about the atlas and the page of licenses and credits can be read.

This page tells what was seen on the day above. When the viewer changes, test again and change the date.
