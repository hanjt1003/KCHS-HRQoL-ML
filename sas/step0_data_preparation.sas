/*=====================================================================================
  STEP 0. Data preparation (KCHS 2024, 2025)
  -------------------------------------------------------------------------------------
  - Input : KCHS raw data (DF.chs24_all, DF.chs25_all) obtained from the KDCA
            District indicators categorized at the median or tertiles
            (DF.Zone2023_Categorical -> 2024 survey, DF.Zone2024_Categorical -> 2025 survey)
  - Steps : (1) restriction to adults aged >= 30 years
            (2) recoding of predictors and the outcome (EQ-5D-3L: full health vs impaired)
            (3) missing_flag = 1 if any variable of the original analysis is missing
                (missing_flag = 0 reproduces the analytic files of the original submission)
            (4) linkage of district indicators by signgu_code
  - Output: DF.M_df24_qlr, DF.M_df25_qlr  (input to step1_descriptive_TableS1_S2.sas)
  Comments are partly in Korean.
=====================================================================================*/

libname DF 'path\to\KCHS_data';

%macro step0(yr, zone);

/*------------------------------- (1)-(2) 대상자 제한 및 변수 생성 --------------------*/
data work.DF_&yr;
    set DF.chs&yr._all;

    	* 30세 이상 추출;

    	if age >= 30;

    format age_10 $8.;
    format age_45 $8.;
    if 19 <= age <= 110 then do ;
    	if age <= 29 then age_10 = '19-29';
    	else if 30 <= age <= 39 then age_10 = '30-39';
    	else if 40 <= age <= 49 then age_10 = '40-49' ;
    	else if 50 <= age <= 59 then age_10 = '50-59' ;
    	else if 60 <= age <= 69 then age_10 = '60-69' ;
    	else if 70 <= age then age_10 = '70+' ;
    end;


    if 19 <= age <= 110 then do ;
    	if age <= 44 then age_45 = '19-44' ;
    	else if 45 <= age <= 64 then age_45 = '45-64' ;
    	else if 65 <= age <= 74 then age_45 = '65-74' ;
    	else if 75 <= age then age_45 = '75+' ;
    end ;


    format educ $16.;

    if sob_01z1 in (1,2) then educ='1.무학' ;
    	else if sob_01z1 = 3 then do ;
    	if sob_02z1=1 then educ='2.초등학교' ;
    	else if sob_02z1 in (2,3,4) then educ='1.무학' ;
    end ;
    	else if sob_01z1 = 4 then do ;
    	if sob_02z1=1 then educ='3.중학교' ;
    	else if sob_02z1 in (2,3,4) then educ='2.초등학교' ;
    end ;
    	else if sob_01z1 = 5 then do ;
    	if sob_02z1=1 then educ='4.고등학교' ;
    	else if sob_02z1 in (2,3,4) then educ='3.중학교' ;
    end ;
    	else if sob_01z1 in (6,7) then do ;
    	if sob_02z1=1 then educ='5.대학교이상' ;
    	else if sob_02z1 in (2,3,4) then educ='4.고등학교' ;
    end ;
    	else if sob_01z1= 8 then do ;
    	if sob_02z1 in (1,2,3,4) then educ='5.대학교이상' ;
    end ;

    if sob_01z1 in (1,2) then educ_T=1 ;
    	else if sob_01z1 = 3 then do ;
    	if sob_02z1=1 then educ_T=2 ;
    	else if sob_02z1 in (2,3,4) then educ_T=1 ;
    end ;
    	else if sob_01z1 = 4 then do ;
    	if sob_02z1=1 then educ_T=3 ;
    	else if sob_02z1 in (2,3,4) then educ_T=2 ;
    end ;
    	else if sob_01z1 = 5 then do ;
    	if sob_02z1=1 then educ_T=4 ;
    	else if sob_02z1 in (2,3,4) then educ_T=3 ;
    end ;
    	else if sob_01z1 in (6,7) then do ;
    	if sob_02z1=1 then educ_T=5 ;
    	else if sob_02z1 in (2,3,4) then educ_T=4 ;
    end ;
    	else if sob_01z1= 8 then do ;
    	if sob_02z1 in (1,2,3,4) then educ_T=5 ;
    end ;


    format job $18.;

    if soa_06z2 in (1,2) then job = "1.전문행정관리직" ;
    else if soa_06z2 in (3) then job = "2.사무직" ;
    else if soa_06z2 in (4,5) then job = "3.판매서비스직" ;
    else if soa_06z2 in (6) then job = "4.농림어업" ;
    else if soa_06z2 in (7,8,9) then job = "5.기능단순노무직" ;
    else if soa_06z2 in (10,88) then job = "6.기타" ;


    format income $14.;

    if fma_13z1 not in (88888, 77777, 99999) then tmp_income=fma_13z1/12;
    if fma_13z1 = 88888 then tmp_income = fma_14z1;

    if (0 <= tmp_income < 200 ) or fma_24z2 in (1,2,3) then income ='2M_less' ;
    if (200 <= tmp_income < 400 ) or fma_24z2 in (4,5) then income ='2M-4M' ;
    if (400 <= tmp_income < 600 ) or fma_24z2 in (6,7) then income ='4M-6M' ;
    if (600 <= tmp_income  ) or fma_24z2 in (8) then income ='6M+' ;


    *-- 경제활동 여부 --;
    if soa_01z1 = 1 then working = 'Y';
    else if soa_01z1 then working = 'N';


    *-- 배우자 유무(0: Spouseless, 1: Spouse) --;
    if sod_02z3 in (1,2) then Spouse_status=0 ;
    else if sod_02z3 in (3:5) then Spouse_status=1 ;



    *-- 주관적 건강수준 (1:Bad, 0:Good) --;
    if qoa_01z1 in (4,5) then ql_a0100 = 1;
    else if qoa_01z1 in (1:3) then ql_a0100 = 0;



    *-- 흡연 현재흡연자 --;

    if smf_01z1 = 1 then do ;
    if sma_01z1 = 2 then do ;
    if sma_03z2 in (1,2) then sm_a0100 = 1 ;
    else if sma_03z2 = 3 then sm_a0100 = 0 ;
    end ;
    else if sma_01z1 in (1,3) then sm_a0100 = 0 ;
    end ;
    else if smf_01z1 = 2 then sm_a0100 = 0 ;


    *-- 간접흡연(SHS) 가정내 --;
    if smc_08z2 in (1,2) then do ;
    	if smc_08z2 = 1 then SHS_home = 1 ;
    	else  SHS_home = 0 ;
    end;
    if smc_09z2 in (1,2,8) then do ;
    	if smc_09z2 = 1 then SHS_exp_home = 1 ;
    	else  SHS_exp_home = 0 ;
    end;

    *-- 간접흡연(SHS) 직장내 --;

    if smc_10z2 = 1 then SHS_exp_workplace = 1 ;
    else  SHS_exp_workplace = 0 ;
    *else if smc_10z2 = 2 then sm_c0900 = 0 ;
    *else if smc_10z2 = 3 then sm_c0900 = . ;




    *-- 흡연+현재 니코틴이 포함된 액상형 전자담배 --;
    if sm_a0100 = 1 or sma_11z1 = 1 then sm_a0100_z=1;
    else sm_a0100_z=0;

    *-- 흡연량 --;
    	if sm_a0100 = 1 and (smb_01z1 <= 12) then sm_a0100_b=1;
    	else if sm_a0100 = 1 and (13 <= smb_01z1 <= 60) then sm_a0100_b=2;
    	else sm_a0100_b=3;



    *-- 고위험 음주 --;
    if dra_01z1 = 1 then do ;
    if drb_01z3 in (2:6) then do ;
    	if sex = 1 then do ;
    		if drb_01z3 in (2:4) then dr_a0500 = 0 ;
    		else if drb_01z3 in (5:6) and drb_03z1 in (1:3) then dr_a0500 = 0 ;
    		else if drb_01z3 in (5:6) and drb_03z1 in (4:5) then dr_a0500 = 1 ;
    		else dr_a0500 = . ;
    	end ;
    	else if sex = 2 then do ;
    		if drb_01z3 in (2:4) then dr_a0500 = 0 ;
    		else if drb_01z3 in (5:6) and drb_03z1 in (1:2) then dr_a0500 = 0 ;
    		else if drb_01z3 in (5:6) and drb_03z1 in (3:5) then dr_a0500 = 1 ;
    		else dr_a0500 = . ;
    	end ;
    end ;
    	else if drb_01z3 = 1 then dr_a0500 = 0 ;
    end ;
    	else if dra_01z1 = 2 then dr_a0500 = 0 ;



    *-- 중등도 이상 신체활동 --;
     * 격렬한 신체활동 ;
    if 0 <= pha_05z1 <= 24 and pha_06z1 = . then do;
    	ph_a0100 = pha_05z1*60;
    end;
    if 0 <= pha_05z1 <= 24 and 0 <= pha_06z1 <= 59 then do;
    	ph_a0100 = (pha_05z1*60) + pha_06z1;
    end;
    if pha_05z1 = . and 0 <= pha_06z1 <= 59 then do;
    	ph_a0100 = pha_06z1;
    end;
    if pha_04z1 in (0:2) then ph_a0200 = 0;
    else if pha_04z1 in (3:7) then do;
    	if ph_a0100 = . then ph_a0200 = .;
    	else if 0 <= ph_a0100 <= 19 then ph_a0200 = 0;
    	else if 20 <= ph_a0100 then ph_a0200 = 1;
    end;

     * 중등도 신체활동 ;
    if 0 <= pha_08z1 <= 24 and pha_09z1 = . then do;
    	ph_a0300 = pha_08z1*60;
    end;
    if 0 <= pha_08z1 <= 24 and 0 <= pha_09z1 <= 59 then do;
    	ph_a0300 = (pha_08z1*60) + pha_09z1;
    end;
    if pha_08z1 = . and 0 <= pha_09z1 <= 59 then do;
    	ph_a0300 = pha_09z1;
    end;
    if pha_07z1 in (0:4) then ph_a0400 = 0;
    else if pha_07z1 in (5:7) then do;
    	if ph_a0300 = . then ph_a0400 = .;
    	else if 0 <= ph_a0300 <= 29 then ph_a0400 = 0;
    	else if 30 <= ph_a0300 then ph_a0400 = 1;
    end;

     * 중등도 이상 신체활동 ;
    if ph_a0200 = 1 or ph_a0400 = 1 then ph_a0500 = 1;
    else if ph_a0200 = 0 and ph_a0400 = 0 then ph_a0500 = 0;

    *-- 걷기 실천 여부 --;
    if 0 <= phb_02z1 <= 24 and phb_03z1 = . then do;
    	ph_b0100 = phb_02z1*60;
    end;
    if 0 <= phb_02z1 <= 24 and 0 <= phb_03z1 <= 59 then do;
    	ph_b0100 = (phb_02z1*60) + phb_03z1;
    end;
    if phb_02z1 = . and 0 <= phb_03z1 <= 59 then do;
    	ph_b0100 = phb_03z1;
    end;
    if phb_01z1 in (0:4) then ph_b0200 = 0;
    else if phb_01z1 in (5:7) then do;
    	if ph_b0100 = . then ph_b0200 = .;   /* 원 코드의 오타(ph_0200) 수정: 결과에는 영향 없음 */
    	else if 0 <= ph_b0100 <= 29 then ph_b0200 = 0;
    	else if 30 <= ph_b0100 then ph_b0200 =1;
    end;

    *----- 근력 강화 운동 실천, 1:≥1/wk, 0:None;
    if EXAMIN_YEAR='2025' then do;
    	if pha_19z1 in (1:6) then do;
    		if pha_19z1 in (2,3,4,5,6) then PA_MSC=1;
    		if pha_19z1 in (1) then PA_MSC=0;
    	end;
    end;

    if EXAMIN_YEAR='2024' then do;
    	if pha_11z1 in (1:6) then do;
    		if pha_11z1 in (2,3,4,5,6) then PA_MSC=1;
    		if pha_11z1 in (1) then PA_MSC=0;
    	end;
    end;


    *----- 건강생활실천(금연, 절주, 걷기를 모두 실천) ;
    if sm_a0100 = 0 and dr_a0500 = 0 and ph_b0200 = 1 then ad_a0100 = 1 ;
    else if sm_a0100 = 1 or dr_a0500 =1 or ph_b0200 = 0 then ad_a0100 = 0 ;


    *-- 아침식사 여부(평균 5일 이상 아침 식사) --;
    if nua_01z2 = 1 then nu_a0200 = 1 ;
    else if nua_01z2 in (2:4) then nu_a0200 = 0 ;


    *-- 영향 표시 인지 --;
    if nuc_02z1 = 1 then do ;
    	if nuc_01z2 = 1 then nu_c0300 = 1 ;
    	else if nuc_01z2 = 2 then nu_c0300 = 0 ;
    end ;
    else if nuc_02z1 = 2 then nu_c0300 = 0 ;


    *-- 영향 표시 활용 --;
    if nuc_02z1 = 1 then do ;
    	if nuc_01z2 = 1 then do ;
    		if nuc_03z1 = 1 then nu_c0400 = 1 ;
    		else if nuc_03z1 = 2 then nu_c0400 = 0 ;
    	end ;
    	else if nuc_01z2 = 2 then nu_c0400 = 0 ;
    end ;
    else if nuc_02z1 = 2 then nu_c0400 = 0 ;


    *-- 비만 여부(BMI≥25, 1:Obesity, 0:Normal) --;
    if (50 <= oba_02z1 <= 210) and (20 <= oba_03z1 <= 180) then ob_a0100 = oba_03z1/(oba_02z1*0.01)**2;
    else ob_a0100 = .;
    if 10 <= ob_a0100 < 50 then ob_a0101 = ob_a0100;
    else ob_a0101 = .;
    if 0 <= ob_a0101 < 10 then ob_a0203 = .;
    else if 10 <= ob_a0101 < 25 then ob_a0203 = 0;
    else if 25 <= ob_a0101 < 50 then ob_a0203 = 1;
    else if ob_a0101 = . then ob_a0203 = .;

    *--- 체중조절시도 (1:Yes, 0:No);
    if obb_01z1 in (1:3) then ob_b0100 = 1 ;
    else if obb_01z1 in (4) then ob_b0100 = 0 ;


    *---- 주관적 체형인지 (1:Overweight, 0:Normal);
    if oba_01z1 in (4,5) then Subjective_body_type = 1 ;
    else if oba_01z1 in (1:3) then Subjective_body_type = 0 ;



    *-- 평균수면시간 --;
    if mtc_17z1 not in (77, 99) and mtc_18z1 not in (77, 99) then do;
    	if  (mtc_17z1*5 + mtc_18z1*2)/7 <= 5 then Sleep_time=1 ;
    	if 5 < (mtc_17z1*5 + mtc_18z1*2)/7 <= 8 then Sleep_time=2 ;
    	if 8 < (mtc_17z1*5 + mtc_18z1*2)/7 <= 12 then Sleep_time=3 ;
    end;

    *-- 스트레스 인지 여부 --;
    if mta_01z1 in (1:2) then mt_a0100 = 1;
    else if mta_01z1 in (3:4) then mt_a0100 = 0;

    *-- 스트레스로 정신상담 여부 --;
    if mta_02z1 = 1 then mta_clinic = 1;
    else  mta_clinic = 0; 

    *-- 우울감 경험 여부 --;
    if mtb_01z1 = 1 then mt_b0100 = 1;
    else if mtb_01z1 = 2 then mt_b0100 = 0;


    *-- 우울증상유병률 / 우울증선별도구(PHQ-9) 점수 총합이 10점 이상 --;
    if mtb_07a1 in (1:4) then tmp_mtb_07a1 = mtb_07a1 - 1 ;
    if mtb_07b1 in (1:4) then tmp_mtb_07b1 = mtb_07b1 - 1 ;
    if mtb_07c1 in (1:4) then tmp_mtb_07c1 = mtb_07c1 - 1 ;
    if mtb_07d1 in (1:4) then tmp_mtb_07d1 = mtb_07d1 - 1 ;
    if mtb_07e1 in (1:4) then tmp_mtb_07e1 = mtb_07e1 - 1 ;
    if mtb_07f1 in (1:4) then tmp_mtb_07f1 = mtb_07f1 - 1 ;
    if mtb_07g1 in (1:4) then tmp_mtb_07g1 = mtb_07g1 - 1 ;
    if mtb_07h1 in (1:4) then tmp_mtb_07h1 = mtb_07h1 - 1 ;
    if mtb_07i1 in (1:4) then tmp_mtb_07i1 = mtb_07i1 - 1 ;
    tmp_mt_b0500 = tmp_mtb_07a1 + tmp_mtb_07b1 + tmp_mtb_07c1 + tmp_mtb_07d1 + tmp_mtb_07e1 + tmp_mtb_07f1 + tmp_mtb_07g1 + tmp_mtb_07h1 + tmp_mtb_07i1 ;
    if 0 <= tmp_mt_b0500 <= 9 then mt_b0500 = 0 ;
    else if 10 <= tmp_mt_b0500 <= 27 then mt_b0500 = 1 ;




    *-- 고혈압 --;
     * 현재 고혈압 ;
    if hya_04z1 = 1 then il_a0200 = 1 ;
    else if hya_04z1 = 2 then il_a0200 = 0 ;

     * 고혈압 약 복용 ;
    if il_a0200 = 1 then do ;
    	if hya_14a2 in (1:2) then do ;
    		if hya_14a2 =1 and 0 <= hya_14b2 < 20 then il_a0600 = 0 ;
    		else if hya_14a2 =1 or 20 <= hya_14b2 <= 31 then il_a0600 = 1 ;
    		else if hya_14a2 =2 then il_a0600 =0 ;
    	end ;
    end ;


    *-- 당뇨 --;
    if dia_04z1 = 1 then il_b0200 = 1 ;
    else if dia_04z1 = 2 then il_b0200 = 0 ;

     * 당뇨 약 복용 ;
    if il_b0200 = 1 then do ;
    	if dia_06z1 = 1 then do ;
    		if dia_13a1 = 1 or dia_13b1 = 1 then il_b0600 = 1 ;
    		else if dia_13a1 = 2 and dia_13b1 = 2 then il_b0600 = 0 ; 
    	end ;
    	else if dia_06z1 = 2 then il_b0600 = 0 ;
    end ;


    *-- 미충족 의료 ;
    if sra_01z3 = 1 then sr_a0500 = 1 ;
    else if sra_01z3 in (2, 3) then sr_a0500 = 0 ;


    *-- 보건기관 이용 여부(최근 1년간) --;
    if hma_01z3 = 1 then ct_a0100 = 1 ;
    else if hma_01z3 = 2 then ct_a0100 = 0 ;


    *--- 사고중독 경험 여부;
    if ira_01z1 = 1 then Injury_Poison = 1 ;
    else if ira_01z1 = 2 then Injury_Poison = 0 ;


    *-- 건강검진 수검 여부 --;
    *if scb_01z1 = 1 then sc_b0100 = 1;
    *else if scb_01z1 = 2 then sc_b0100 = 0;





    *---- 행복감 지수(1:Dissatisfied, 0:Satisfied) ;
    if qoc_07z1 in (0:5) then Life_Satisfaction=1;
    else if qoc_07z1 in (6:10) then Life_Satisfaction=0;


    *----- 침상와병 경험 여부(2025년);
    if qoa_02z1 = 1 then Bedridden_Exp=1;
    else if qoa_02z1=2 then Bedridden_Exp=0;

    *----- 질병 손상으로 결근결석 경험 여부(2025년);
    if qoa_04z1 = 1 then Sickness_Absence=1;
    else if qoa_04z1 in (2,3) then Sickness_Absence=0;



    *--- 삶의 질 지수(EQ-5D Index) ;
    if qoc_01z1 in (1:3) then ql_c0100 = (qoc_01z1=2) ;
    if qoc_01z1 in (1:3) then ql_c0200 = (qoc_01z1=3) ;

    if qoc_02z1 in (1:3) then ql_c0300 = (qoc_02z1=2) ;
    if qoc_02z1 in (1:3) then ql_c0400 = (qoc_02z1=3) ;

    if qoc_03z1 in (1:3) then ql_c0500 = (qoc_03z1=2) ;
    if qoc_03z1 in (1:3) then ql_c0600 = (qoc_03z1=3) ;

    if qoc_04z1 in (1:3) then ql_c0700 = (qoc_04z1=2) ;
    if qoc_04z1 in (1:3) then ql_c0800 = (qoc_04z1=3) ;

    if qoc_05z1 in (1:3) then ql_c0900 = (qoc_05z1=2) ;
    if qoc_05z1 in (1:3) then ql_c1000 = (qoc_05z1=3) ;

    if qoc_01z1 in (1:3) & qoc_02z1 in (1:3) & qoc_03z1 in (1:3) & qoc_04z1 in (1:3) & qoc_05z1 in (1:3) then do ;
    	ql_c1100 = (qoc_01z1=3 or qoc_02z1=3 or qoc_03z1=3 or qoc_04z1=3 or qoc_05z1=3) ;
    	ql_c1200 = 1 - (0.05 + 0.096*ql_c0100 + 0.418*ql_c0200 + 0.046*ql_c0300 + 0.136*ql_c0400 + 0.051*ql_c0500 + 0.208*ql_c0600 
    					+ 0.037*ql_c0700 + 0.151*ql_c0800 + 0.043*ql_c0900 + 0.158*ql_c1000 + 0.05*ql_c1100) ;
    	if qoc_01z1 = 1 & qoc_02z1 = 1 & qoc_03z1 = 1 & qoc_04z1 = 1 & qoc_05z1 = 1 then ql_c1200 = 1 ;
    end;

    *----- EQ-5D Binary (0:Full Health, 1:Impaired) ;
    if ql_c1200^=. then do;
    	if ql_c1200 = 1 then EQ_5D_bin = 0; 
    	else if ql_c1200 < 1 then EQ_5D_bin = 1; 
    end;


    keep 

    ql_a0100
    sm_a0100
    SHS_home
    SHS_exp_home
    SHS_exp_workplace
    dr_a0500
    ph_a0500
    PA_MSC
    ad_a0100
    nu_a0200
    nu_c0300
    nu_c0400
    ob_a0203
    ob_b0100
    Subjective_body_type
    Sleep_time
    mt_a0100
    mta_clinic
    mt_b0100
    il_a0200
    il_a0600
    il_b0200
    il_b0600
    sr_a0500
    ct_a0100
    Injury_Poison
    Life_Satisfaction
    Bedridden_Exp
    Sickness_Absence

    ql_c1200
    EQ_5D_bin qoc_01z1 qoc_02z1 qoc_03z1 qoc_04z1 qoc_05z1
    age_10
    age_45
    educ
    educ_T
    job
    income
    working
    Spouse_status
    EXAMIN_YEAR
    exmprs_no
    age
    sex
    CTPRVN_CODE
    PBHLTH_CODE
    SPOT_NO
    HSHLD_CODE
    MBHLD_CODE
    DONG_TY_CODE
    HOUSE_TY_CODE
    signgu_code
    kstrata
    wt_h
    wt_p
    mbhld_co
    reside_adult_co
    fma_19z3
    fma_04z1
    ;
run;

/*------------------------------- (3) 결측 표시 (원 분석의 제외 조건) ------------------*/
data work.DF_&yr;
    set work.DF_&yr;

	if ql_a0100=. or sm_a0100=. or SHS_home=. or SHS_exp_home=. or SHS_exp_workplace=. or dr_a0500=. or ph_a0500=. or PA_MSC=. or ad_a0100=. or
		nu_a0200=. or nu_c0300=. or nu_c0400=. or ob_a0203=. or ob_b0100=. or Subjective_body_type=. or Sleep_time=. or mt_a0100=. or 
		mta_clinic=. or mt_b0100=. or il_a0200=. or il_b0200=. or sr_a0500=. or ct_a0100=. or Injury_Poison=. or Life_Satisfaction=. or 
		/* Bedridden_Exp=. or Sickness_Absence=. or */ EQ_5D_bin=. or age_10='' or educ='' or job='' or income='' or working='' or Spouse_status=. or sex=''
		then missing_flag = 1;   /* ← 변경: delete 대신 표시만 (Excluded, 결측군) */
	    else missing_flag = 0;   /*                          (Included, 분석군) */

run;

/*------------------------------- (4) 시군구 지표 연결 ---------------------------------*/
proc sort data=work.DF_&yr; by signgu_code; run;
proc sort data=DF.&zone;    by signgu_code; run;

data DF.M_df&yr._qlr;
    merge work.DF_&yr(in=a) DF.&zone(in=b);
    by signgu_code;
    if a;
run;

%mend step0;

%step0(24, Zone2023_Categorical);
%step0(25, Zone2024_Categorical);
