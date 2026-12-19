import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../blocs/history_cubit.dart';
import '../models/prediction.dart';
import '../models/scan_time.dart';
import '../services/history_service.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import '../widgets/app_card.dart';
import '../widgets/scan_row.dart';
import 'result_screen.dart';

/// History (tab). Matches design/History.dc.html.
class HistoryScreen extends StatelessWidget {
  const HistoryScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return BlocBuilder<HistoryCubit, HistoryState>(
      builder: (context, state) {
        final now = DateTime.now();
        final today = state.records
            .where((r) => isSameDay(r.date, now))
            .toList();
        final earlier = state.records
            .where((r) => !isSameDay(r.date, now))
            .toList();
        return SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(
            AppSpace.screenSide,
            AppSpace.screenTopTab,
            AppSpace.screenSide,
            20,
          ),
          child: Gapped(
            gap: AppSpace.sectionGap,
            children: [
              Row(
                crossAxisAlignment: CrossAxisAlignment.baseline,
                textBaseline: TextBaseline.alphabetic,
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Flexible(child: Text('History', style: AppText.screenTitle)),
                  const SizedBox(width: 12),
                  Text(
                    '${state.total} scan${state.total == 1 ? '' : 's'}',
                    style: AppText.mono14Secondary,
                  ),
                ],
              ),
              // Filter pills; scrolls sideways if large text makes them too wide.
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                clipBehavior: Clip.none,
                child: Semantics(
                  container: true,
                  label: 'Filter scans',
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      for (final (i, f) in HistoryFilter.values.indexed) ...[
                        if (i > 0) const SizedBox(width: 8),
                        _FilterChip(
                          label: switch (f) {
                            HistoryFilter.all => 'All',
                            HistoryFilter.diseased => 'Diseased',
                            HistoryFilter.healthy => 'Healthy',
                          },
                          selected: state.filter == f,
                          onTap: () =>
                              context.read<HistoryCubit>().setFilter(f),
                        ),
                      ],
                    ],
                  ),
                ),
              ),
              if (state.error != null)
                Text(
                  state.error!,
                  style: AppText.caption13.copyWith(
                    color: AppColors.warningText,
                  ),
                ),
              if (state.loading && state.records.isEmpty)
                const Padding(
                  padding: EdgeInsets.only(top: 24),
                  child: Center(
                    child: SizedBox(
                      width: 28,
                      height: 28,
                      child: CircularProgressIndicator(
                        strokeWidth: 3,
                        color: AppColors.primary,
                      ),
                    ),
                  ),
                )
              else if (state.records.isEmpty)
                _Empty(total: state.total),
              if (today.isNotEmpty) _Group(title: 'Today', records: today),
              if (earlier.isNotEmpty)
                _Group(title: 'Earlier', records: earlier),
            ],
          ),
        );
      },
    );
  }
}

class _Empty extends StatelessWidget {
  const _Empty({required this.total});

  final int total;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Text(
        total == 0
            ? 'No scans yet. Scan a leaf and it will be saved here.'
            : 'No scans match this filter.',
        style: AppText.body16,
      ),
    );
  }
}

class _Group extends StatelessWidget {
  const _Group({required this.title, required this.records});

  final String title;
  final List<ScanRecord> records;

  @override
  Widget build(BuildContext context) {
    return Gapped(
      gap: 8,
      children: [
        SectionLabel(title),
        for (final r in records)
          ScanRow(
            record: r,
            subtitle: '${r.crop} · ${formatScanTime(r.date, withToday: false)}',
            onTap: () => Navigator.of(context).push(ResultScreen.savedRoute(r)),
          ),
      ],
    );
  }
}

/// Filter pill: 44 tall, padding 0 18, 1.5 px border.
class _FilterChip extends StatelessWidget {
  const _FilterChip({
    required this.label,
    required this.selected,
    required this.onTap,
  });

  final String label;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      selected: selected,
      child: Material(
        color: selected ? AppColors.text : Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(999),
          side: BorderSide(
            color: selected ? AppColors.text : AppColors.inputBorder,
            width: 1.5,
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          onTap: onTap,
          child: Container(
            height: 44,
            padding: const EdgeInsets.symmetric(horizontal: 18),
            alignment: Alignment.center,
            child: Text(
              label,
              style: AppText.sans(
                size: 15,
                weight: selected ? FontWeight.w600 : FontWeight.w500,
                color: selected ? Colors.white : AppColors.text,
              ),
            ),
          ),
        ),
      ),
    );
  }
}
