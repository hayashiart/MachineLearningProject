import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import 'app_colors.dart';

/// Typography roles from design/DESIGN.md.
///
/// Letter-spacing in CSS is given in em; Flutter takes logical pixels, so
/// `-0.03em` at 40px becomes `-1.2`.
abstract final class AppText {
  // ---- Display: Bricolage Grotesque ----

  static TextStyle display({
    required double size,
    double lineHeight = 1.05,
    double letterSpacingEm = -0.03,
    Color color = AppColors.text,
  }) => GoogleFonts.bricolageGrotesque(
    fontSize: size,
    fontWeight: FontWeight.w700,
    height: lineHeight,
    letterSpacing: size * letterSpacingEm,
    color: color,
  );

  /// Screen title, 36 px.
  static TextStyle get screenTitle => display(size: 36);

  /// Home headline, 40 px.
  static TextStyle get homeHeadline => display(size: 40);

  /// Result disease name, 44 px.
  static TextStyle get resultTitle => display(size: 44);

  /// Uncertain headline, 34 px, line-height 1.1.
  static TextStyle get uncertainTitle => display(size: 34, lineHeight: 1.1);

  /// App name, 24 px, -0.02em.
  static TextStyle get appName =>
      display(size: 24, lineHeight: 1.2, letterSpacingEm: -0.02);

  // ---- Body: IBM Plex Sans ----

  static TextStyle sans({
    required double size,
    FontWeight weight = FontWeight.w400,
    double? lineHeight,
    Color color = AppColors.text,
    double? letterSpacing,
  }) => GoogleFonts.ibmPlexSans(
    fontSize: size,
    fontWeight: weight,
    height: lineHeight,
    color: color,
    letterSpacing: letterSpacing,
  );

  static TextStyle get body16 =>
      sans(size: 16, lineHeight: 1.5, color: AppColors.textSecondary);
  static TextStyle get body15 => sans(size: 15, lineHeight: 1.4);
  static TextStyle get body15Secondary =>
      sans(size: 15, lineHeight: 1.5, color: AppColors.textSecondary);
  static TextStyle get caption13 =>
      sans(size: 13, lineHeight: 1.4, color: AppColors.textSecondary);
  static TextStyle get caption14 =>
      sans(size: 14, color: AppColors.textSecondary);
  static TextStyle get rowTitle => sans(size: 16, weight: FontWeight.w600);
  static TextStyle get headerTitle => sans(size: 17, weight: FontWeight.w600);
  static TextStyle get label15 => sans(size: 15, weight: FontWeight.w600);

  /// Section label: 13 px, 600, uppercase, 0.06em.
  static TextStyle get sectionLabel => sans(
    size: 13,
    weight: FontWeight.w600,
    color: AppColors.textSecondary,
    letterSpacing: 13 * 0.06,
  );

  /// Buttons.
  static TextStyle button(double size, {Color color = Colors.white}) =>
      sans(size: size, weight: FontWeight.w600, color: color);

  /// Bottom tab label.
  static TextStyle tabLabel({required bool active}) => sans(
    size: 12,
    weight: active ? FontWeight.w600 : FontWeight.w500,
    color: active ? AppColors.primary : AppColors.textSecondary,
  );

  // ---- Numbers: IBM Plex Mono ----

  static TextStyle mono({
    required double size,
    Color color = AppColors.text,
    FontWeight weight = FontWeight.w500,
  }) =>
      GoogleFonts.ibmPlexMono(fontSize: size, fontWeight: weight, color: color);

  static TextStyle get mono13 => mono(size: 13);
  static TextStyle get mono13Secondary =>
      mono(size: 13, color: AppColors.textSecondary);
  static TextStyle get mono13Primary =>
      mono(size: 13, color: AppColors.primary);
  static TextStyle get mono14Secondary =>
      mono(size: 14, color: AppColors.textSecondary);
  static TextStyle get mono15 => mono(size: 15);
  static TextStyle get mono28Warning =>
      mono(size: 28, color: AppColors.warningNumber);
}
