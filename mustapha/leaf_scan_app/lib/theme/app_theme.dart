import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import 'app_colors.dart';

/// Spacing and shape tokens from design/DESIGN.md.
abstract final class AppSpace {
  static const double screenSide = 20;
  static const double screenTopTab = 60;
  static const double screenTopPushed = 56;
  static const double sectionGap = 20;
  static const double sectionGapLarge = 24;
  static const double cardPadding = 18;
  static const double cardGap = 12;
}

abstract final class AppRadius {
  static const double card = 20;
  static const double button = 20;
  static const double row = 16;
  static const double thumb = 12;
  static const double input = 12;
  static const double settingsButton = 14;
  static const double pill = 999;
}

abstract final class AppTheme {
  static ThemeData get light {
    final base = ThemeData(
      useMaterial3: true,
      brightness: Brightness.light,
      scaffoldBackgroundColor: AppColors.background,
      colorScheme: const ColorScheme.light(
        primary: AppColors.primary,
        onPrimary: Colors.white,
        secondary: AppColors.primaryDark,
        surface: AppColors.surface,
        onSurface: AppColors.text,
        error: AppColors.warning,
        outline: AppColors.border,
      ),
      dividerColor: AppColors.divider,
      splashFactory: InkSparkle.splashFactory,
    );
    // google_fonts 8.x builds its TextTheme on package:material_ui, which is a
    // different class from this SDK's TextTheme, so only the family is applied
    // here. Every Text in the app uses an explicit AppText style anyway.
    return base.copyWith(
      textTheme: base.textTheme.apply(
        fontFamily: GoogleFonts.ibmPlexSans().fontFamily,
        bodyColor: AppColors.text,
        displayColor: AppColors.text,
      ),
    );
  }
}
