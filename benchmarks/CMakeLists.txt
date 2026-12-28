add_executable(project_benchmarks benchmark_gpr.cpp)
set_target_properties(
  project_benchmarks PROPERTIES OUTPUT_NAME "${PROJECT_NAME}_benchmarks"
)
target_link_libraries(
  project_benchmarks
  PRIVATE benchmark::benchmark_main project_core project_options project_warnings
)

add_executable(gpr_quality EXCLUDE_FROM_ALL quality.cpp)
target_link_libraries(gpr_quality PRIVATE project_core project_options project_warnings)
