/*=====================================================================================
  STEP 1 (v2): 교차분석 (Table S1, Table S2) 및 항목별 결측표
  -------------------------------------------------------------------------------------
  v1 대비 수정
   - 비가중 χ²: ODS ChiSq 대신 PROC FREQ의 OUTPUT OUT=(PCHI) 사용  → χ²/p 누락 문제 해결
   - 빈도/%   : ODS CrossTabFreqs 대신 OUTPCT OUT= 사용
   - 유의성 표시: p 결측이면 공란 (SAS에서 결측 < 0.001 로 판정되어 *** 가 붙던 문제 해결)
   - 가중 분석 : 본 실행 전 3-0절 진단 단계로 ODS 출력 구조 확인
   - 가중 유병률: SURVEYMEANS 대신 SURVEYFREQ 행%+CI 사용
  ※ 1절, 2절(데이터 준비, 항목별 결측표)은 v1과 동일 - 이미 정상 출력됨
=====================================================================================*/

libname DF 'path\to\KCHS_data';
%let OUTDIR = path\to\output;

/*------------------------------- 0. 설정 (v1과 동일, 수정하신 값 그대로) -------------*/
%let STRATA = STRATA;
%let PSU    = CLUSTER;
%let WT     = W;
%let EXCL_RULE = MODEL;

%let NUM_MODEL = ql_a0100 sm_a0100 SHS_home SHS_exp_home SHS_exp_workplace dr_a0500 ph_a0500 PA_MSC
                 nu_a0200 nu_c0300 nu_c0400 ob_a0203 ob_b0100 Subjective_body_type Sleep_time
                 mt_a0100 mta_clinic mt_b0100 il_a0200 il_b0200 sr_a0500 ct_a0100 Injury_Poison
                 Life_Satisfaction sex;
%let CHR_MODEL = age_10 income working;
%let REGION    = c_Suicide c_Hyper c_Diab c_Park c_Sports c_Culture c_Elderly c_Fiscal c_Traffic c_Docs;
%let NUM_EXTRA = ad_a0100 Spouse_status;
%let CHR_EXTRA = educ job;
%let OUTCOME   = EQ_5D_bin;
%let TAB_VARS  = sex age_10 income working
                 ql_a0100 sm_a0100 SHS_home SHS_exp_home SHS_exp_workplace dr_a0500 ph_a0500 PA_MSC
                 nu_a0200 nu_c0300 nu_c0400 ob_a0203 ob_b0100 Subjective_body_type Sleep_time
                 mt_a0100 mta_clinic mt_b0100 il_a0200 il_b0200 sr_a0500 ct_a0100 Injury_Poison
                 Life_Satisfaction
                 &REGION;


/*------------------------------- 1. 데이터 준비 (v1과 동일) ---------------------------*/
%macro prep(yr);
data work.D&yr;
    set DF.M_df&yr._qlr;     /* step0 출력 (EQ-5D 문항 qoc_01z1~qoc_05z1 포함; 대상자 수는 이전 _flag 자료와 동일) */
    if cmiss(of &NUM_MODEL &NUM_EXTRA &OUTCOME) > 0 or cmiss(of &CHR_MODEL &CHR_EXTRA) > 0
       then flag_original = 1; else flag_original = 0;
    if cmiss(of &NUM_MODEL &OUTCOME &REGION) > 0 or cmiss(of &CHR_MODEL) > 0
       then flag_model = 1; else flag_model = 0;
    %if &EXCL_RULE = MODEL %then %do; excluded = flag_model;    %end;
    %else                         %do; excluded = flag_original; %end;
    n_missing_model = cmiss(of &NUM_MODEL &OUTCOME &REGION) + cmiss(of &CHR_MODEL);
run;
%mend;
%prep(24);
%prep(25);


/*------------------------------- 2. 항목별 결측표 (v1과 동일) -------------------------*/
%macro missing_table(yr);
proc sql noprint;
    create table work.MISS&yr (Year char(4), Variable char(32), N_total num,
                               N_missing num, Pct_missing num, N_missing_in_excluded num);
quit;
%let allvars = &NUM_MODEL &CHR_MODEL &OUTCOME &REGION &NUM_EXTRA &CHR_EXTRA;
%let i = 1;
%do %while (%scan(&allvars, &i) ne );
    %let v = %scan(&allvars, &i);
    proc sql noprint;
        insert into work.MISS&yr
        select "20&yr", "&v", count(*), sum(missing(&v)),
               round(100*sum(missing(&v))/count(*), 0.01), sum(missing(&v) and excluded=1)
        from work.D&yr;
    quit;
    %let i = %eval(&i + 1);
%end;
%mend;
%missing_table(24);
%missing_table(25);
data work.MISS_ALL; set work.MISS24 work.MISS25; run;


/*=====================================================================================
  3-0. [진단] 가중 분석 ODS 출력 구조 확인  ★ 처음 한 번만 실행해서 결과를 확인하세요
       - 아래 PROC PRINT 결과(열 이름, Label1 값)를 보내 주시면 4절을 그에 맞게 확정합니다.
       - 4절이 정상 작동하면 이 절은 건너뛰어도 됩니다.
=====================================================================================*/
ods trace on;
proc surveyfreq data=work.D24 nomcar;
    strata &STRATA; cluster &PSU; weight &WT;
    tables excluded*sex*&OUTCOME / row chisq;
    ods output CrossTabs=_diag_ct ChiSq=_diag_cs;
run;
ods trace off;
title "[진단] SURVEYFREQ CrossTabs 열 구조";  proc contents data=_diag_ct varnum; run;
title "[진단] SURVEYFREQ CrossTabs 내용";     proc print data=_diag_ct(obs=20); run;
title "[진단] SURVEYFREQ ChiSq 내용";         proc print data=_diag_cs; run;
title;


/*=====================================================================================
  3. Table S1: 포함자(excluded=0) vs 제외자(excluded=1) — 비가중, 열%, Pearson χ²
=====================================================================================*/
%macro tableS1(yr);
proc datasets lib=work nolist; delete S1F&yr S1C&yr; quit;
%let i = 1;
%do %while (%scan(&TAB_VARS, &i) ne );
    %let v = %scan(&TAB_VARS, &i);
    proc freq data=work.D&yr noprint;
        tables &v*excluded / chisq outpct out=_ct;   /* 결측은 자동 제외 (MISSING 옵션 없음) */
        output out=_cs pchi;                          /* _PCHI_ (χ²), P_PCHI (p), DF_PCHI */
    run;
    data _ct2; length Variable $32 Level $40;
        set _ct;
        Variable="&v"; Level=strip(vvalue(&v));
        keep Variable Level excluded COUNT PCT_COL;
    run;
    data _cs2; length Variable $32;
        set _cs;
        Variable="&v"; ChiSq=_PCHI_; DF=DF_PCHI; P=P_PCHI;
        keep Variable ChiSq DF P;
    run;
    proc append base=work.S1F&yr data=_ct2 force; run;
    proc append base=work.S1C&yr data=_cs2 force; run;
    %let i = %eval(&i + 1);
%end;

proc sql;
    create table work.TableS1_&yr as
    select a.Variable, a.Level,
           a.COUNT as n_Included, round(a.PCT_COL,0.1) as pct_Included,
           b.COUNT as n_Excluded, round(b.PCT_COL,0.1) as pct_Excluded,
           m.N_missing_in_excluded as n_Missing_in_Excluded,
           round(c.ChiSq,0.01) as ChiSq, c.DF, c.P,
           case when c.P is null then ''
                when c.P<0.001 then '***' when c.P<0.01 then '**' when c.P<0.05 then '*' else '' end as Sig
    from (select * from work.S1F&yr where excluded=0) as a
         left join (select * from work.S1F&yr where excluded=1) as b on a.Variable=b.Variable and a.Level=b.Level
         left join work.S1C&yr  as c on a.Variable=c.Variable
         left join work.MISS&yr as m on a.Variable=m.Variable
    order by a.Variable, a.Level;
quit;
%mend;
%tableS1(24);
%tableS1(25);


/*=====================================================================================
  4. Table S2: 분석대상(excluded=0) Full Health(0) vs Impaired(1)
     (A) 비가중: OUTPCT/OUTPUT 사용 (안정적)
     (B) 가중  : SURVEYFREQ (excluded를 첫 층으로 둔 3원표 → 분석대상 domain)
=====================================================================================*/
%macro tableS2(yr);
proc datasets lib=work nolist; delete S2F&yr S2C&yr S2WF&yr S2WC&yr; quit;
%let i = 1;
%do %while (%scan(&TAB_VARS, &i) ne );
    %let v = %scan(&TAB_VARS, &i);

    /* (A) 비가중 */
    proc freq data=work.D&yr(where=(excluded=0)) noprint;
        tables &v*&OUTCOME / chisq outpct out=_ct;
        output out=_cs pchi;
    run;
    data _ct2; length Variable $32 Level $40;
        set _ct; Variable="&v"; Level=strip(vvalue(&v));
        keep Variable Level &OUTCOME COUNT PCT_ROW;
    run;
    data _cs2; length Variable $32;
        set _cs; Variable="&v"; ChiSq=_PCHI_; P=P_PCHI; keep Variable ChiSq P;
    run;

    /* (B) 가중 + Rao-Scott */
    ods exclude all;
    proc surveyfreq data=work.D&yr nomcar;
        strata &STRATA; cluster &PSU; weight &WT;
        tables excluded*&v*&OUTCOME / row chisq;
        ods output CrossTabs=_wct ChiSq=_wcs;
    run;
    ods exclude none;

    data _wct2; length Variable $32 Level $40;
        set _wct;
        where excluded=0 and not missing(&v) and not missing(&OUTCOME);
        Variable="&v"; Level=strip(vvalue(&v));
        keep Variable Level &OUTCOME RowPercent;
    run;
    /* ChiSq 표: Label1(항목명) / nValue1(숫자값) 구조. 대소문자·공백 차이에 대비해 upcase/index 사용 */
    data _wcs2; length Variable $32;
        set _wcs end=last;
        where excluded=0;
        retain RS_ChiSq RS_P;
        Variable="&v";
        if index(upcase(Label1),'RAO-SCOTT CHI-SQUARE') then RS_ChiSq=nValue1;
        if upcase(strip(Label1))='PR > CHISQ' then RS_P=nValue1;
        if last then output;
        keep Variable RS_ChiSq RS_P;
    run;

    proc append base=work.S2F&yr  data=_ct2  force; run;
    proc append base=work.S2C&yr  data=_cs2  force; run;
    proc append base=work.S2WF&yr data=_wct2 force; run;
    proc append base=work.S2WC&yr data=_wcs2 force; run;
    %let i = %eval(&i + 1);
%end;

proc sql;
    create table work.TableS2_&yr as
    select a.Variable, a.Level,
           a.COUNT as n_FullHealth, round(a.PCT_ROW,0.1) as pct_FullHealth,
           b.COUNT as n_Impaired,   round(b.PCT_ROW,0.1) as pct_Impaired,
           round(wa.RowPercent,0.1) as wpct_FullHealth,
           round(wb.RowPercent,0.1) as wpct_Impaired,
           round(c.ChiSq,0.01) as Pearson_ChiSq, c.P as Pearson_P,
           round(w.RS_ChiSq,0.01) as RaoScott_ChiSq, w.RS_P as RaoScott_P,
           case when w.RS_P is null then ''
                when w.RS_P<0.001 then '***' when w.RS_P<0.01 then '**' when w.RS_P<0.05 then '*' else '' end as Sig_RS
    from (select * from work.S2F&yr where &OUTCOME=0) as a
         left join (select * from work.S2F&yr  where &OUTCOME=1) as b  on a.Variable=b.Variable  and a.Level=b.Level
         left join (select * from work.S2WF&yr where &OUTCOME=0) as wa on a.Variable=wa.Variable and a.Level=wa.Level
         left join (select * from work.S2WF&yr where &OUTCOME=1) as wb on a.Variable=wb.Variable and a.Level=wb.Level
         left join work.S2C&yr  as c on a.Variable=c.Variable
         left join work.S2WC&yr as w on a.Variable=w.Variable
    order by a.Variable, a.Level;
quit;

/* 리뷰어1 Minor 2: SRH 열% */
proc freq data=work.D&yr(where=(excluded=0)) noprint;
    tables ql_a0100*&OUTCOME / outpct out=work.SRH_colpct_&yr;
run;
%mend;
%tableS2(24);
%tableS2(25);


/*=====================================================================================
  5. 가중 유병률: SURVEYFREQ 행% + 95% CI (excluded=0 행이 분석대상)
=====================================================================================*/
%macro wprev(yr);
ods exclude all;
proc surveyfreq data=work.D&yr nomcar;
    strata &STRATA; cluster &PSU; weight &WT;
    tables excluded*&OUTCOME / row cl;
    ods output CrossTabs=_wp;
run;
ods exclude none;
data work.WPREV_&yr;
    length Year $4;
    set _wp;
    where excluded=0 and &OUTCOME=1;
    Year="20&yr";
run;
%mend;
%wprev(24);
%wprev(25);
data work.WPREV_ALL; set work.WPREV_24 work.WPREV_25; run;
title "가중 유병률 (분석대상)"; proc print data=work.WPREV_ALL; run; title;


/*=====================================================================================
  6. 엑셀 저장 (파일명에 v2)
=====================================================================================*/
%macro xport(ds, sheet);
proc export data=work.&ds outfile="&OUTDIR.\Step1_Crosstab_Results_&EXCL_RULE._v2.xlsx"
            dbms=xlsx replace; sheet="&sheet";
run;
%mend;
%xport(MISS_ALL,      Missing_by_item);
%xport(TableS1_24,    TableS1_2024);
%xport(TableS1_25,    TableS1_2025);
%xport(TableS2_24,    TableS2_2024);
%xport(TableS2_25,    TableS2_2025);
%xport(SRH_colpct_24, SRH_colpct_2024);
%xport(SRH_colpct_25, SRH_colpct_2025);
%xport(WPREV_ALL,     Weighted_prevalence);


/*=====================================================================================
  7. Python 분석용 데이터셋 (v1과 동일 - 이미 만들었으면 생략 가능)
=====================================================================================*/
data DF.R_df24;     set work.D24(where=(excluded=0)); drop flag_original flag_model n_missing_model; run;
data DF.R_df25;     set work.D25(where=(excluded=0)); drop flag_original flag_model n_missing_model; run;
data DF.R_df24_all; set work.D24; run;
data DF.R_df25_all; set work.D25; run;
