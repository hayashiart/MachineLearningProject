import 'package:flutter/material.dart';

import '../theme/app_colors.dart';

/// Toggle switch: 52 x 30 track, 24 px knob, primary on / #7C8C82 off.
/// The hit area is 56 x 44 (minimum touch target), matching the mockup.
class AppToggle extends StatelessWidget {
  const AppToggle({
    super.key,
    required this.value,
    required this.onChanged,
    this.semanticLabel,
  });

  final bool value;
  final ValueChanged<bool> onChanged;
  final String? semanticLabel;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      toggled: value,
      label: semanticLabel,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: () => onChanged(!value),
        child: SizedBox(
          width: 56,
          height: 44,
          child: Stack(
            children: [
              Positioned(
                left: 2,
                top: 7,
                child: AnimatedContainer(
                  duration: const Duration(milliseconds: 160),
                  width: 52,
                  height: 30,
                  decoration: BoxDecoration(
                    color: value ? AppColors.primary : AppColors.toggleOff,
                    borderRadius: BorderRadius.circular(999),
                  ),
                ),
              ),
              AnimatedPositioned(
                duration: const Duration(milliseconds: 160),
                curve: Curves.easeOut,
                left: value ? 27 : 5,
                top: 10,
                child: Container(
                  width: 24,
                  height: 24,
                  decoration: const BoxDecoration(
                    color: Colors.white,
                    shape: BoxShape.circle,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
