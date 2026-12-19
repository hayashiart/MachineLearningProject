import 'package:flutter/material.dart';

import '../models/prediction.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import 'app_icons.dart';

/// Pill chip with icon + word. Status is never shown by colour alone.
class StatusChip extends StatelessWidget {
  const StatusChip({super.key, required this.status});

  final ScanStatus status;

  @override
  Widget build(BuildContext context) {
    final (bg, fg, icon, word) = switch (status) {
      ScanStatus.diseased => (
        AppColors.warningSoft,
        AppColors.warningText,
        AppIcon.alertTriangle,
        'Disease detected',
      ),
      ScanStatus.healthy => (
        AppColors.primarySoft,
        AppColors.primaryDark,
        AppIcon.checkCircle,
        'Healthy',
      ),
      ScanStatus.uncertain => (
        AppColors.neutralChip,
        AppColors.neutralChipText,
        AppIcon.helpCircle,
        'Not sure',
      ),
    };
    return Container(
      padding: const EdgeInsets.fromLTRB(8, 6, 12, 6),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(999),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          AppIconWidget(icon, size: 20, color: fg),
          const SizedBox(width: 8),
          Text(
            word,
            style: AppText.sans(size: 14, weight: FontWeight.w600, color: fg),
          ),
        ],
      ),
    );
  }
}

/// Small inline status (16 px icon + 13 px word) used on History rows.
class InlineStatus extends StatelessWidget {
  const InlineStatus({super.key, required this.status});

  final ScanStatus status;

  @override
  Widget build(BuildContext context) {
    final (fg, icon, word) = switch (status) {
      ScanStatus.diseased => (
        AppColors.warningText,
        AppIcon.alertTriangleSmall,
        'Diseased',
      ),
      ScanStatus.healthy => (
        AppColors.primaryDark,
        AppIcon.checkCircle,
        'Healthy',
      ),
      ScanStatus.uncertain => (
        AppColors.neutralChipText,
        AppIcon.helpCircle,
        'Not sure',
      ),
    };
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        AppIconWidget(icon, size: 16, color: fg, strokeWidth: 2.25),
        const SizedBox(width: 4),
        Text(
          word,
          style: AppText.sans(size: 13, weight: FontWeight.w600, color: fg),
        ),
      ],
    );
  }
}

/// Server status pill on Home: a dot plus a word.
class ServerChip extends StatelessWidget {
  const ServerChip({super.key, required this.label, required this.online});

  final String label;
  final bool online;

  @override
  Widget build(BuildContext context) {
    final bg = online ? AppColors.primarySoft : AppColors.neutralChip;
    final fg = online ? AppColors.primaryDark : AppColors.neutralChipText;
    final dot = online ? AppColors.primary : AppColors.toggleOff;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(999),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(color: dot, shape: BoxShape.circle),
          ),
          const SizedBox(width: 6),
          Text(
            label,
            style: AppText.sans(size: 13, weight: FontWeight.w500, color: fg),
          ),
        ],
      ),
    );
  }
}
