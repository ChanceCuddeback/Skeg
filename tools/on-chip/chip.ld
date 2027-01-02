/* A Cortex-M4F with more memory than most, so that nothing but time matters. */
/* Each scene has to be in this list, or it is thrown away. */
ENTRY(linear_2_1_20)
EXTERN(linear_2_1_20 linear_6_2_20 linear_12_4_10 linear_12_4_20)
EXTERN(exact_2_1_20 exact_6_2_20 exact_12_4_10 exact_12_4_20)
EXTERN(linear_walls exact_walls)
EXTERN(cone_rocket cone_portions cone_ilqr cone_tube cone_backup cone_backup_portions)
EXTERN(tube_none tube_fixed tube_backup tube_growing tube_ilqr)
EXTERN(cart_pole_ilqr cart_pole_mpc)
EXTERN(safety_cart safety_drone)
EXTERN(ur5e_torques ur5e_mass ur5e_accelerations ur5e_follow ur5e_slopes ur5e_guarded)
EXTERN(legs_forces legs_mass legs_accelerations legs_torques legs_stand legs_bumped legs_walk legs_decide legs_plan legs_sense legs_touch legs_feel legs_spot)
EXTERN(human_walk human_plan human_limbs human_sense human_touch human_feel human_spot human_choose)
EXTERN(map_see map_go map_feel map_spot map_safe map_pieces)
SECTIONS
{
  .text 0x08000000 : { KEEP(*(.text.scene*)) *(.text .text.*) *(.rodata .rodata.*) }
  .data 0x20000000 : { *(.data .data.*) *(.bss .bss.*) *(COMMON) }
  /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) }
}
