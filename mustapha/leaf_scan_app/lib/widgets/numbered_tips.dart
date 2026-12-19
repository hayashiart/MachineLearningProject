import 'package:flutter/material.dart';

import '../theme/app_text_styles.dart';

/// Mono "01" "02" "03" in primary, then the tip text. Gap 10 between rows.
class NumberedTips extends StatelessWidget {
  const NumberedTips({super.key, required this.tips, this.lineHeight = 1.4});

  final List<String> tips;
  final double lineHeight;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: [
        for (var i = 0; i < tips.length; i++) ...[
          if (i > 0) const SizedBox(height: 10),
          Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            children: [
              Text(
                (i + 1).toString().padLeft(2, '0'),
                style: AppText.mono13Primary,
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  tips[i],
                  style: AppText.sans(size: 15, lineHeight: lineHeight),
                ),
              ),
            ],
          ),
        ],
      ],
    );
  }
}
