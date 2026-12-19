import 'package:flutter/material.dart';

import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import 'app_icons.dart';

enum AppTab { scan, history, settings }

/// White bar, top border, tabs 48 px tall, padding 8 16 22.
class BottomNav extends StatelessWidget {
  const BottomNav({super.key, required this.current, required this.onSelect});

  final AppTab current;
  final ValueChanged<AppTab> onSelect;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 22),
      decoration: const BoxDecoration(
        color: AppColors.surface,
        border: Border(top: BorderSide(color: AppColors.border)),
      ),
      child: Row(
        children: [
          _Tab(
            icon: AppIcon.camera,
            label: 'Scan',
            active: current == AppTab.scan,
            onTap: () => onSelect(AppTab.scan),
          ),
          _Tab(
            icon: AppIcon.clock,
            label: 'History',
            active: current == AppTab.history,
            onTap: () => onSelect(AppTab.history),
          ),
          _Tab(
            icon: AppIcon.sliders,
            label: 'Settings',
            active: current == AppTab.settings,
            onTap: () => onSelect(AppTab.settings),
          ),
        ],
      ),
    );
  }
}

class _Tab extends StatelessWidget {
  const _Tab({
    required this.icon,
    required this.label,
    required this.active,
    required this.onTap,
  });

  final AppIcon icon;
  final String label;
  final bool active;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final color = active ? AppColors.primary : AppColors.textSecondary;
    return Expanded(
      child: Semantics(
        selected: active,
        button: true,
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(12),
          child: ConstrainedBox(
            constraints: const BoxConstraints(minHeight: 48),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                AppIconWidget(icon, color: color),
                const SizedBox(height: 4),
                Text(label, style: AppText.tabLabel(active: active)),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
