import 'package:flutter/material.dart';

import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import 'app_icons.dart';

/// Filled primary button: primary fill, white text, radius 20.
class PrimaryButton extends StatelessWidget {
  const PrimaryButton({
    super.key,
    required this.label,
    required this.onPressed,
    this.icon,
    this.height = 60,
    this.fontSize = 17,
    this.iconSize = 24,
    this.gap = 10,
  });

  final String label;
  final VoidCallback? onPressed;
  final AppIcon? icon;
  final double height;
  final double fontSize;
  final double iconSize;
  final double gap;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: height,
      width: double.infinity,
      child: Material(
        color: AppColors.primary,
        borderRadius: BorderRadius.circular(AppRadius.button),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          onTap: onPressed,
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (icon != null) ...[
                AppIconWidget(icon!, size: iconSize, color: Colors.white),
                SizedBox(width: gap),
              ],
              Flexible(
                child: Text(
                  label,
                  style: AppText.button(fontSize),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Outline button: 1.5 px primary border, primaryDark text.
class OutlineButton extends StatelessWidget {
  const OutlineButton({
    super.key,
    required this.label,
    required this.onPressed,
    this.icon,
    this.height = 56,
    this.fontSize = 16,
    this.iconSize = 22,
    this.gap = 10,
    this.radius = AppRadius.button,
    this.borderColor = AppColors.primary,
    this.textColor = AppColors.primaryDark,
  });

  final String label;
  final VoidCallback? onPressed;
  final AppIcon? icon;
  final double height;
  final double fontSize;
  final double iconSize;
  final double gap;
  final double radius;
  final Color borderColor;
  final Color textColor;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: height,
      width: double.infinity,
      child: Material(
        color: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(radius),
          side: BorderSide(color: borderColor, width: 1.5),
        ),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          onTap: onPressed,
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (icon != null) ...[
                AppIconWidget(icon!, size: iconSize, color: textColor),
                SizedBox(width: gap),
              ],
              Flexible(
                child: Text(
                  label,
                  style: AppText.button(fontSize, color: textColor),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Borderless text button, primaryDark text (Uncertain "Show the closest match").
class GhostButton extends StatelessWidget {
  const GhostButton({
    super.key,
    required this.label,
    required this.onPressed,
    this.height = 52,
  });

  final String label;
  final VoidCallback? onPressed;
  final double height;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: height,
      width: double.infinity,
      child: Material(
        color: Colors.transparent,
        borderRadius: BorderRadius.circular(AppRadius.button),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          onTap: onPressed,
          child: Center(
            child: Text(
              label,
              style: AppText.button(16, color: AppColors.primaryDark),
            ),
          ),
        ),
      ),
    );
  }
}

/// 48 x 48 round icon button used in pushed-screen headers.
class HeaderIconButton extends StatelessWidget {
  const HeaderIconButton({
    super.key,
    required this.icon,
    required this.onPressed,
    required this.semanticLabel,
    this.color = AppColors.text,
  });

  final AppIcon icon;
  final VoidCallback? onPressed;
  final String semanticLabel;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: semanticLabel,
      child: SizedBox(
        width: 48,
        height: 48,
        child: Material(
          color: Colors.transparent,
          shape: const CircleBorder(),
          clipBehavior: Clip.antiAlias,
          child: InkWell(
            onTap: onPressed,
            child: Center(child: AppIconWidget(icon, color: color)),
          ),
        ),
      ),
    );
  }
}
