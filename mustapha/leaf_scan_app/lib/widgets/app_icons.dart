import 'package:flutter/material.dart';
import 'package:flutter_svg/flutter_svg.dart';

/// Outline icons copied from the design mockups (Lucide-style, 24 px grid,
/// 2 px stroke). Each icon is the inner SVG markup of the design file.
enum AppIcon {
  leaf('<path d="M5 19c0-8 5-13 14-14 0 9-5 14-14 14z"/><path d="M5 19l7-7"/>'),
  camera(
    '<path d="M4 8h3l2-2h6l2 2h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
  ),
  image(
    '<rect x="4" y="5" width="16" height="14" rx="2"/><path d="M4 16l5-5 4 4 3-3 4 4"/>',
  ),
  clock('<circle cx="12" cy="12" r="8"/><path d="M12 8v4l3 2"/>'),
  sliders(
    '<path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>',
  ),
  chevronRight('<path d="M9 6l6 6-6 6"/>'),
  chevronLeft('<path d="M15 5l-7 7 7 7"/>'),
  alertTriangle('<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>'),
  alertTriangleSmall('<path d="M12 4l9 16H3z"/><path d="M12 10v4"/>'),
  checkCircle(
    '<circle cx="12" cy="12" r="8"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
  ),
  helpCircle(
    '<circle cx="12" cy="12" r="8"/><path d="M9.8 9.6a2.3 2.3 0 114.2 1.2c-.7.9-2 1.3-2 2.6M12 16.4v.4"/>',
  ),
  x('<path d="M6 6l12 12M18 6L6 18"/>'),
  zap('<path d="M13 3L6 13h5l-1 8 7-10h-5z"/>'),
  refresh(
    '<path d="M20 11a8 8 0 00-14.5-4M4 4v4h4"/><path d="M4 13a8 8 0 0014.5 4M20 20v-4h-4"/>',
  );

  const AppIcon(this.markup);
  final String markup;
}

class AppIconWidget extends StatelessWidget {
  const AppIconWidget(
    this.icon, {
    super.key,
    this.size = 24,
    this.color,
    this.strokeWidth = 2,
  });

  final AppIcon icon;
  final double size;
  final Color? color;
  final double strokeWidth;

  @override
  Widget build(BuildContext context) {
    final c = color ?? IconTheme.of(context).color ?? const Color(0xFF12261C);
    final hex = c.toARGB32().toRadixString(16).padLeft(8, '0').substring(2);
    final svg =
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        'fill="none" stroke="#$hex" stroke-width="$strokeWidth" '
        'stroke-linecap="round" stroke-linejoin="round">${icon.markup}</svg>';
    return SvgPicture.string(
      svg,
      width: size,
      height: size,
      excludeFromSemantics: true,
    );
  }
}
