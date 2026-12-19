import 'package:flutter/material.dart';

import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import 'app_icons.dart';

/// Photo placeholder: imagePlaceholder fill, leaf outline, mono caption.
class LeafPlaceholder extends StatelessWidget {
  const LeafPlaceholder({
    super.key,
    required this.height,
    this.iconSize = 72,
    this.caption = 'Leaf photo',
    this.radius = 20,
  });

  final double height;
  final double iconSize;
  final String caption;
  final double radius;

  @override
  Widget build(BuildContext context) {
    return Container(
      height: height,
      width: double.infinity,
      decoration: BoxDecoration(
        color: AppColors.imagePlaceholder,
        borderRadius: BorderRadius.circular(radius),
      ),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          AppIconWidget(
            AppIcon.leaf,
            size: iconSize,
            color: AppColors.textSecondary,
            strokeWidth: 1,
          ),
          const SizedBox(height: 8),
          Text(caption, style: AppText.mono13Secondary),
        ],
      ),
    );
  }
}

/// Square thumbnail used in ScanRow.
class LeafThumbnail extends StatelessWidget {
  const LeafThumbnail({super.key, this.size = 56});

  final double size;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: AppColors.imagePlaceholder,
        borderRadius: BorderRadius.circular(12),
      ),
      child: const Center(
        child: AppIconWidget(
          AppIcon.leaf,
          size: 24,
          color: AppColors.textSecondary,
          strokeWidth: 1.75,
        ),
      ),
    );
  }
}
