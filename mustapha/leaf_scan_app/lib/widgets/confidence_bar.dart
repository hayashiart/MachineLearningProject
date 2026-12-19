import 'package:flutter/material.dart';

import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';

/// Label, mono percentage, 6 px track with filled bar.
class ConfidenceBar extends StatelessWidget {
  const ConfidenceBar({
    super.key,
    required this.label,
    required this.value,
    this.highlight = false,
    this.highlightColor = AppColors.warning,
  });

  final String label;

  /// 0..1
  final double value;

  /// Top result: bold label and [highlightColor] fill.
  final bool highlight;
  final Color highlightColor;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Expanded(
              child: Text(
                label,
                style: AppText.sans(
                  size: 15,
                  weight: highlight ? FontWeight.w600 : FontWeight.w400,
                ),
              ),
            ),
            const SizedBox(width: 12),
            Text('${(value * 100).round()}%', style: AppText.mono(size: 15)),
          ],
        ),
        const SizedBox(height: 6),
        ClipRRect(
          borderRadius: BorderRadius.circular(3),
          child: SizedBox(
            height: 6,
            child: LayoutBuilder(
              builder: (context, constraints) => Stack(
                children: [
                  Container(color: AppColors.divider),
                  Container(
                    width: constraints.maxWidth * value.clamp(0, 1),
                    decoration: BoxDecoration(
                      color: highlight
                          ? AppColors.warning
                          : AppColors.textSecondary,
                      borderRadius: BorderRadius.circular(3),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }
}
