import 'dart:io';

import 'package:flutter/material.dart';

import '../models/prediction.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import 'app_icons.dart';
import 'leaf_placeholder.dart';
import 'status_chip.dart';

/// Row item: thumbnail, title, subtitle, confidence, status / chevron.
///
/// [compact] matches the Home "Last scan" row (72 min height, 52 thumbnail,
/// warning-coloured percentage and a chevron). The default matches History
/// rows (76 min height, 56 thumbnail, inline status under the percentage).
class ScanRow extends StatelessWidget {
  const ScanRow({
    super.key,
    required this.record,
    required this.subtitle,
    required this.onTap,
    this.compact = false,
  });

  final ScanRecord record;
  final String subtitle;
  final VoidCallback onTap;
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final thumbSize = compact ? 52.0 : 56.0;
    return Material(
      color: AppColors.surface,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(AppRadius.row),
        side: const BorderSide(color: AppColors.border),
      ),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: ConstrainedBox(
          constraints: BoxConstraints(minHeight: compact ? 72 : 76),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(10, 10, 14, 10),
            child: Row(
              children: [
                _Thumb(path: record.photoPath, size: thumbSize),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(record.diseaseTitle, style: AppText.rowTitle),
                      SizedBox(height: compact ? 2 : 3),
                      Text(subtitle, style: AppText.caption14),
                    ],
                  ),
                ),
                const SizedBox(width: 12),
                if (compact) ...[
                  Text(
                    record.percent,
                    style: AppText.mono(
                      size: 15,
                      color: record.healthy
                          ? AppColors.text
                          : AppColors.warningNumber,
                    ),
                  ),
                  const SizedBox(width: 12),
                  const AppIconWidget(
                    AppIcon.chevronRight,
                    size: 20,
                    color: AppColors.textSecondary,
                  ),
                ] else
                  Column(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(record.percent, style: AppText.mono15),
                      const SizedBox(height: 3),
                      InlineStatus(status: record.status),
                    ],
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// Photo thumbnail, falling back to the leaf placeholder.
class _Thumb extends StatelessWidget {
  const _Thumb({required this.path, required this.size});

  final String path;
  final double size;

  @override
  Widget build(BuildContext context) {
    final file = File(path);
    if (path.isEmpty || !file.existsSync()) return LeafThumbnail(size: size);
    return ClipRRect(
      borderRadius: BorderRadius.circular(AppRadius.thumb),
      child: Image.file(
        file,
        width: size,
        height: size,
        fit: BoxFit.cover,
        cacheWidth: (size * 3).round(),
        errorBuilder: (_, _, _) => LeafThumbnail(size: size),
      ),
    );
  }
}
