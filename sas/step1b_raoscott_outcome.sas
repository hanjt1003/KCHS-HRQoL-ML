/*=====================================================================================
  Step 1b. Table S1/S2 보완 (v2 실행 후 추가 실행)
   (1) Table S1: EQ-5D 결과변수(EQ_5D_bin) 포함 vs 제외 행 + χ²
   (2) Table S2: Rao-Scott χ² — ChiSq ODS 표를 "원자료 그대로" 쌓아서 엑셀로 내보냄
       (라벨 이름에 의존하지 않도록, 파싱은 Python/엑셀에서 수행)
   입력: v2 7절에서 저장한 DF.R_df24_all, DF.R_df25_all (excluded 플래그 포함 전체 자료)
=====================================================================================*/
%let OUTDIR = path\to\output;
%let STRATA = kstrata;
%let PSU    = SPOT_NO;
%let WT     = wt_p;
%let OUTCOME = EQ_5D_bin;
%let REGION  = c_Suicide c_Hyper c_Diab c_Park c_Sports c_Culture c_Elderly c_Fiscal c_Traffic c_Docs;
%let TAB_VARS = sex age_10 income working
                ql_a0100 sm_a0100 SHS_home SHS_exp_home SHS_exp_workplace dr_a0500 ph_a0500 PA_MSC
                nu_a0200 nu_c0300 nu_c0400 ob_a0203 ob_b0100 Subjective_body_type Sleep_time
                mt_a0100 mta_clinic mt_b0100 il_a0200 il_b0200 sr_a0500 ct_a0100 Injury_Poison
                Life_Satisfaction &REGION;

/*----------------------------- (1) Table S1 결과변수 행 -----------------------------*/
%macro s1_outcome(yr);
proc freq data=DF.R_df&yr._all noprint;
    tables &OUTCOME*excluded / chisq outpct out=_o;
    output out=_oc pchi;
run;
data S1_outcome_&yr; length Year $4; set _o; Year="20&yr"; keep Year &OUTCOME excluded COUNT PCT_COL; run;
data S1_outcome_chi_&yr; length Year $4; set _oc; Year="20&yr"; keep Year _PCHI_ DF_PCHI P_PCHI; run;
%mend;
%s1_outcome(24);
%s1_outcome(25);
data S1_outcome;     set S1_outcome_24 S1_outcome_25; run;
data S1_outcome_chi; set S1_outcome_chi_24 S1_outcome_chi_25; run;

/*----------------------------- (2) Rao-Scott 원자료 -----------------------------*/
%macro rs_raw(yr);
proc datasets lib=work nolist; delete RS_raw&yr; quit;
%let i = 1;
%do %while (%scan(&TAB_VARS, &i) ne );
    %let v = %scan(&TAB_VARS, &i);
    ods exclude all;
    proc surveyfreq data=DF.R_df&yr._all nomcar;
        strata &STRATA; cluster &PSU; weight &WT;
        tables excluded*&v*&OUTCOME / chisq;
        ods output ChiSq=_rs;
    run;
    ods exclude none;
    /* 열 이름이 무엇이든 문자형/숫자형 값을 모두 보존 */
    data _rs2; length Year $4 Variable $32 Table_txt $200 Label_txt $60 cValue_txt $40;
        set _rs;
        Year="20&yr"; Variable="&v"; obsno=_n_;
        Table_txt = Table;
        array _c _character_;
        do over _c;
            if upcase(vname(_c)) in ('LABEL1','LABEL') then Label_txt = _c;
            if upcase(vname(_c)) in ('CVALUE1','CVALUE') then cValue_txt = _c;
        end;
        array _n _numeric_;
        do over _n;
            if upcase(vname(_n)) in ('NVALUE1','NVALUE') then nValue = _n;
            if upcase(vname(_n)) = 'EXCLUDED' then layer = _n;
        end;
        keep Year Variable obsno Table_txt layer Label_txt cValue_txt nValue;
    run;
    proc append base=RS_raw&yr data=_rs2 force; run;
    %let i = %eval(&i + 1);
%end;
%mend;
%rs_raw(24);
%rs_raw(25);
data RS_raw; set RS_raw24 RS_raw25; run;

/* 확인용: 첫 변수(sex)만 출력 창에 표시 */
title "Rao-Scott 원자료 확인 (sex)";
proc print data=RS_raw(where=(Variable='sex')); run;
title;

/*----------------------------- 내보내기 -----------------------------*/
%macro xp(ds, sheet);
proc export data=&ds outfile="&OUTDIR\Step1b_RaoScott_Outcome.xlsx" dbms=xlsx replace; sheet="&sheet"; run;
%mend;
%xp(S1_outcome,     S1_outcome);
%xp(S1_outcome_chi, S1_outcome_chi);
%xp(RS_raw,         RS_raw);
