import 'package:flutter/material.dart';

import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import 'app_icons.dart';
import 'buttons.dart';

/// Header for pushed screens: padding 56 12 8, 48 px leading button,
/// 17/600 title, 48 px trailing slot.
class PushedHeader extends StatelessWidget {
  const PushedHeader({
    super.key,
    required this.title,
    required this.leadingIcon,
    required this.leadingLabel,
    required this.onLeading,
    this.trailing,
    this.foreground = AppColors.text,
  });

  final String title;
  final AppIcon leadingIcon;
  final String leadingLabel;
  final VoidCallback onLeading;
  final Widget? trailing;
  final Color foreground;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 56, 12, 8),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          HeaderIconButton(
            icon: leadingIcon,
            onPressed: onLeading,
            semanticLabel: leadingLabel,
            color: foreground,
          ),
          Text(title, style: AppText.headerTitle.copyWith(color: foreground)),
          trailing ?? const SizedBox(width: 48, height: 48),
        ],
      ),
    );
  }
}
