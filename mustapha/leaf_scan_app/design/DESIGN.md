# LeafScan mobile app — design spec

Hand-off for implementing the app from the design. The six HTML files beside this
file are the screen mockups (plain HTML + inline CSS, 390 x 844 phone frames).
Open them in a browser to see each screen; copy layout, spacing and colours from them.

## Screens and flow

| File | Screen | Opens from | Leads to |
| --- | --- | --- | --- |
| Main.dc.html | Home (tab: Scan) | app start | Camera, Result (last scan), History, Settings |
| Camera.dc.html | Camera viewfinder | Home "Scan a leaf" | Result or Uncertain after the photo |
| Result.dc.html | Result (scrolls) | Camera, History row, Home last scan | Camera ("Scan another leaf"), History |
| Uncertain.dc.html | Uncertain result | Camera, when the server returns `uncertain: true` | Camera (retake), Result (show closest match) |
| History.dc.html | History (tab) | bottom bar | Result |
| Settings.dc.html | Settings (tab) | bottom bar | — |

Bottom navigation bar with three tabs: Scan (Home), History, Settings.
Camera, Result and Uncertain are full screens pushed on top of the tabs.

## Colours

| Token | Hex | Use |
| --- | --- | --- |
| background | #F3F6F1 | screen background |
| surface | #FFFFFF | cards, bottom bar |
| border | #D5DED6 | card and bar borders |
| divider | #E7ECE7 | thin lines inside cards, bar tracks |
| text | #12261C | headings, body |
| textSecondary | #4E6157 | captions, labels, inactive tabs |
| primary | #1F7A4D | main buttons, active tab, healthy, numbered tips |
| primaryDark | #165C39 | outline-button text |
| primarySoft | #E1EFE6 | "Server connected" and "Connected" chips |
| warning | #B4530A | disease bar, "Clear history" outline |
| warningText | #8A3D06 | "Disease detected" chip text, Diseased label |
| warningSoft | #FBEBDD | "Disease detected" chip background |
| warningNumber | #9A4508 | confidence number on Result |
| neutralChip | #E3E8EE / #2B3F55 | "Not sure" chip background / text |
| imagePlaceholder | #DCE7DD | photo placeholders, row thumbnails |
| cameraBackground | #0E1A14 | camera screen |
| cameraSurface | #1B2B22 | camera preview, side buttons |

Status is never shown by colour alone: each chip also has an icon and a word.

## Typography

| Role | Font | Size / weight |
| --- | --- | --- |
| Screen title | Bricolage Grotesque | 36–44 px, 700, letter-spacing -0.03em |
| Home headline | Bricolage Grotesque | 40 px, 700 |
| App name | Bricolage Grotesque | 24 px, 700 |
| Body | IBM Plex Sans | 15–16 px, 400 |
| Button | IBM Plex Sans | 16–19 px, 600 |
| Section label | IBM Plex Sans | 13 px, 600, uppercase, letter-spacing 0.06em, textSecondary |
| Numbers (confidence, times, tips) | IBM Plex Mono | 13–28 px, 500 |
| Bottom tab label | IBM Plex Sans | 12 px, 600 active / 500 inactive |

All three fonts are on Google Fonts.

## Spacing and shape

- Screen padding: 20 px sides; 60 px top on tab screens (below the status bar).
- Gap between sections: 20–24 px; inside cards: 10–14 px.
- Card: white, 1 px border, radius 20, padding 18.
- Primary button: height 60–72, radius 20, primary fill, white text.
- Outline button: height 52–56, radius 20, 1.5 px primary border, primaryDark text.
- Chips: radius 999 (pill).
- Row items (History, last scan): min height 72–76, radius 16, 56 px thumbnail with radius 12.
- Bottom bar: white, top border, tabs 48 px tall, padding 8 16 22.
- Minimum touch target 44 px.

## Icons

Outline icons, 24 px, 2 px stroke (Lucide-style): camera, image, clock, sliders,
chevron-right, alert-triangle, check-circle, help-circle, x, zap, refresh. No emoji.

## Shared components to build

- PrimaryButton, OutlineButton
- Card, SectionLabel
- StatusChip: variants diseased (warning), healthy (primary), uncertain (neutral)
- ScanRow: thumbnail, title, subtitle, confidence, status
- NumberedTips: mono "01" "02" "03" in primary, then text
- ConfidenceBar: label, mono percentage, 6 px track with filled bar
- BottomNav
- Toggle switch (Settings): 52 x 30 track, 24 px knob, primary when on, #7C8C82 when off

## Data shown on Result

From the server `/predict` response: crop, disease, confidence, top3 (label + confidence),
description, advice (list), heatmap (base64 PNG drawn over the photo), uncertain (bool).
The Photo / Heatmap toggle shows or hides the heatmap layer.
