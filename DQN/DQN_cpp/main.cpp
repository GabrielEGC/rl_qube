#include<bits/stdc++.h>
#include<Eigen/Dense>
#define ld long double
#define vi std::vector<int>
#define vd std::vector<ld>
#define EV Eigen::VectorXd
#define EM Eigen::MatrixXd
template<typename T>
void dbg(T a){std::cout<<a<<std::endl;}
template<typename T1, typename T2>
void dbg(T1 a,T2 b){std::cout<<a<<", "<<b<<std::endl;}
template<typename T1, typename T2, typename T3>
void dbg(T1 a,T2 b,T3 c){std::cout<<a<<b<<c<<std::endl;}

int m0=5,m1=50,m2=50,m3=5;
int nz=m0*m1+m1*m2+m2*m3+m1+m2+m3;
double gamm=0.995;
vd u_actions={-5,-3,0,3,5};

EM phiAct(const EM& x){
	//return x.array().tanh().matrix();
	return x.unaryExpr([](double v){return v>0?v:0.01*v;});
}
EM dphi(const EM& x){
    //return (1-x.array().square()).matrix();
	return x.unaryExpr([](double v){return v>0?1.0:0.01;});
}
EM QN(const EM& xk,EV& z){
	//dbg("QN",xk.size(),z.size());
    int ix=0;
    Eigen::Map<EM> w1(z.data()+ix,m1,m0);ix+=m1*m0;
	Eigen::Map<EM> w2(z.data()+ix,m2,m1);ix+=m2*m1;
	Eigen::Map<EM> w3(z.data()+ix,m3,m2);ix+=m3*m2;
	Eigen::Map<EV> b1(z.data()+ix,m1);ix+=m1;
	Eigen::Map<EV> b2(z.data()+ix,m2);ix+=m2;
	Eigen::Map<EV> b3(z.data()+ix,m3);ix+=m3;
	//dbg("casted");
    EM z0(5,xk.cols());
	z0.row(0)=xk.row(0);
	z0.row(1)=xk.row(1).array().sin();
	z0.row(2)=xk.row(1).array().cos();
	z0.row(3)=xk.row(2);
	z0.row(4)=xk.row(3);
	//dbg("z0do");
    EM z1=phiAct(w1*z0+b1.replicate(1,z0.cols()));
    EM z2=phiAct(w2*z1+b2.replicate(1,z1.cols()));
    EM z3=w3*z2+b3.replicate(1,z2.cols());
	//dbg("z3");
    return z3;
}
void Jc(ld& J,const EM&xk,const vi&i_uk,const EM&rk,const EM&xkp1,const vi&islast, EV&zB, EV&z){
	int ix=0;
    Eigen::Map<EM> w1(z.data()+ix,m1,m0);ix+=m1*m0;
	Eigen::Map<EM> w2(z.data()+ix,m2,m1);ix+=m2*m1;
	Eigen::Map<EM> w3(z.data()+ix,m3,m2);ix+=m3*m2;
	Eigen::Map<EV> b1(z.data()+ix,m1);ix+=m1;
	Eigen::Map<EV> b2(z.data()+ix,m2);ix+=m2;
	Eigen::Map<EV> b3(z.data()+ix,m3);ix+=m3;

    Eigen::RowVectorXd yk=rk+gamm*(QN(xkp1,zB).colwise().maxCoeff());
	for(int i=0;i<islast.size();i++){
    	if(islast[i]) yk(i)=rk(i);
	}
	EM z0(5,xk.cols());

	z0.row(0)=xk.row(0);
	z0.row(1)=xk.row(1).array().sin();
	z0.row(2)=xk.row(1).array().cos();
	z0.row(3)=xk.row(2);
	z0.row(4)=xk.row(3);
    EM z1=phiAct(w1*z0+b1.replicate(1,z0.cols()));
    EM z2=phiAct(w2*z1+b2.replicate(1,z1.cols()));
    EM z3=w3*z2+b3.replicate(1,z2.cols());

    J=0;
	for(int i=0;i<i_uk.size();i++) J+=(yk(i)-z3(i_uk[i],i))*(yk(i)-z3(i_uk[i],i));
	J/=i_uk.size();
}
//JdJ(J,dJ,xk_V,i_uk_V,rk_V,xkp1_V,islast_V,zB,z);
void JdJ(ld& J,EV& dJ,const EM&xk,const vi&i_uk,const EM&rk,const EM&xkp1,const vi&islast, EV&zB, EV&z){
	int ix=0;
    Eigen::Map<EM> w1(z.data()+ix,m1,m0);ix+=m1*m0;
	Eigen::Map<EM> w2(z.data()+ix,m2,m1);ix+=m2*m1;
	Eigen::Map<EM> w3(z.data()+ix,m3,m2);ix+=m3*m2;
	Eigen::Map<EV> b1(z.data()+ix,m1);ix+=m1;
	Eigen::Map<EV> b2(z.data()+ix,m2);ix+=m2;
	Eigen::Map<EV> b3(z.data()+ix,m3);ix+=m3;
	//dbg("JdJ",rk.size());
	//dbg("AA",AA.size());
    Eigen::RowVectorXd yk=rk+gamm*(QN(xkp1,zB).colwise().maxCoeff());
	//dbg("EM yk");
	for(int i=0;i<islast.size();i++){
    	if(islast[i]) yk(i)=rk(i);
	}
	EM z0(5,xk.cols());
	//dbg("z0");
	z0.row(0)=xk.row(0);
	z0.row(1)=xk.row(1).array().sin();
	z0.row(2)=xk.row(1).array().cos();
	z0.row(3)=xk.row(2);
	z0.row(4)=xk.row(3);
    EM z1=phiAct(w1*z0+b1.replicate(1,z0.cols()));
    EM z2=phiAct(w2*z1+b2.replicate(1,z1.cols()));
    EM z3=w3*z2+b3.replicate(1,z2.cols());
	//dbg("J");
    J=0;
	for(int i=0;i<i_uk.size();i++) J+=(yk(i)-z3(i_uk[i],i))*(yk(i)-z3(i_uk[i],i));
	J/=i_uk.size();
	
	EM dJ_da3=EM::Zero(m3,xk.cols());
	for(int i=0;i<i_uk.size();i++) dJ_da3(i_uk[i],i)=-2*(yk(i)-z3(i_uk[i],i))/i_uk.size();
	EM dJ_da2=dphi(z2).array()*(w3.transpose()*dJ_da3).array();
	EM dJ_da1=dphi(z1).array()*(w2.transpose()*dJ_da2).array();

	EM dJ_dw3=dJ_da3*z2.transpose();
	EM dJ_dw2=dJ_da2*z1.transpose();
	EM dJ_dw1=dJ_da1*z0.transpose();

	EV dJ_db3=dJ_da3.rowwise().sum();
	EV dJ_db2=dJ_da2.rowwise().sum();
	EV dJ_db1=dJ_da1.rowwise().sum();
	int total_size=dJ_dw1.size()+dJ_dw2.size()+dJ_dw3.size()+dJ_db1.size()+dJ_db2.size()+dJ_db3.size();
	dJ=EV(total_size);
	//dbg("DJF");
	double* p=dJ.data();
	std::memcpy(p,dJ_dw1.data(),dJ_dw1.size()*sizeof(double));
	std::memcpy(p+=dJ_dw1.size(),dJ_dw2.data(),dJ_dw2.size()*sizeof(double));
	std::memcpy(p+=dJ_dw2.size(),dJ_dw3.data(),dJ_dw3.size()*sizeof(double));
	std::memcpy(p+=dJ_dw3.size(),dJ_db1.data(),dJ_db1.size()*sizeof(double));
	std::memcpy(p+=dJ_db1.size(),dJ_db2.data(),dJ_db2.size()*sizeof(double));
	std::memcpy(p+=dJ_db2.size(),dJ_db3.data(),dJ_db3.size()*sizeof(double));
}
template<typename FuncDx>
void get_next_states(EV& xkp1, FuncDx dx, const EV&x, const EV&u){
	EV k1,k2,k3,k4;
	ld dt=0.01;ld t=0;
	k1=dx(t,x,u);
	k2=dx(t+dt/2,x+dt*k1/2,u);
	k3=dx(t+dt/2,x+dt*k2/2,u);
	k4=dx(t+dt,x+dt*k3,u);
	xkp1=x+(k1+2*k2+2*k3+k4)*dt/6;t=t+dt;
}
EV f(ld t,const EV& x,const EV& u){
	EV dx(4);
	ld x2=x(1),x3=x(2),x4=x(3);
	dx[0]=x3;
	dx[1]=x4;
	dx[2]=-(u(0)*2.831319433965669E+36-x3*1.189154162265581E+35+(x4*x4)*sin(x2)*7.450900222424054E+34+cos(x2)*sin(x2)*8.499224556044183E+36-(x3*x3)*pow(cos(x2),2.0)*sin(x2)*7.450900222424054E+34-x3*x4*cos(x2)*sin(x2)*1.507711574419926E+35)/(pow(cos(x2),2.0)*1.490281971984434E+35-3.031321951234715E+35);
	dx[3]=(sin(x2)*6.915643800375012E+37-pow(cos(x2),2.0)*sin(x2)*1.719843086634823E+37+u(0)*cos(x2)*5.596794229932135E+36-x3*cos(x2)*2.350653576571497E+35+(x3*x3)*pow(cos(x2),3.0)*sin(x2)*1.507711574419926E+35-(x3*x3)*cos(x2)*sin(x2)*6.062643902469429E+35+(x4*x4)*cos(x2)*sin(x2)*1.472852369548941E+35-x3*x4*pow(cos(x2),2.0)*sin(x2)*2.980360088969622E+35)/(pow(cos(x2),2.0)*2.980563943968868E+35-6.062643902469429E+35);
	return dx;
}
ld rwrd(const EV&xkp1,const EV&xk,const EV&u){
    //Q=diag([0.1;1;0.001;0.001]);R=diag(0.001);
    ld g=-0.1*(xkp1(0)*xkp1(0))-1*(abs(xkp1(1))-M_PI)*(abs(xkp1(1))-M_PI)-0.001*(xkp1(2)*xkp1(2)+xkp1(3)*xkp1(3)+0.1*u(0)*u(0));
    if(abs(xkp1(0))<0.3&&abs(abs(xkp1(1))-M_PI)<0.3&&abs(xkp1(2))<0.3&&abs(xkp1(3))<0.3){
       g=g+1;
    }
	return g/10;
}

void test_finite_difference();

int main(int argc, char** argv){
	EV z=0.5*EV::Random(nz);
	if(argc>1){
		if(char(argv[1][0])=='t'){
			test_finite_difference();
			return 0;
		}else if(char(argv[1][0])=='i'){
			std::ifstream file("z.txt");
			if(!file.is_open()){
				std::cerr<<"Failed to open the file!"<<std::endl;
				return 1;
			}
			dbg("inserting z from file...\n");
			std::vector<double> tempVec;
			double value;
			while(file>>value){tempVec.push_back(value);}
			file.close();
			Eigen::VectorXd z(tempVec.size());
			for(size_t i=0;i<tempVec.size();i++){z(i)=tempVec[i];}
		}
	}

	
	std::srand(static_cast<unsigned int>(std::time(nullptr)));
	EV xkmin(4);xkmin<<-M_PI/2,-M_PI-M_PI/6,-20,-32;
	EV xkmax(4);xkmax<<M_PI/2,M_PI+M_PI/6,20,32;
	EV zB=z;
	EV dJ;ld J;
	int RBsize=25000;
	EM xk_V(4,RBsize),rk_V(1,RBsize),xkp1_V(4,RBsize);
	vi i_uk_V(RBsize),islast_V(RBsize);
	int itmax=250;int i=-1;
	for(int ep=0;;ep++){
		EV xk=0.3*EV::Random(4);EV xkp1;EV u(1);
		if(i==RBsize) break;
		for(int it=0;it<itmax;it++){
			i++;if(i==RBsize) break;
			i_uk_V[i]=rand()%5;
			u<<u_actions[i_uk_V[i]];
			get_next_states(xkp1,f,xk,u);
			xkp1_V.col(i)=xkp1;
			xk_V.col(i)=xk;
			rk_V(0,i)=rwrd(xkp1,xk,u);
			islast_V[i]=0;
			xk=xkp1;
			if(((xk.array()<xkmin.array())||(xk.array()>xkmax.array())).any()){
				rk_V(0,i)=-1+rk_V(0,i)*(1-powl((ld)gamm,(ld)(itmax-1-it)))/(1-gamm);//CARE
				//rk_V(0,i)=10*rk_V(0,i)-1;
				islast_V[i]=1;
				break;
			}
			if(it==itmax-1){
				islast_V[i]=1;
				break;
			}
		}
	}
	dbg("RBFilled, startign SGD",i);
	int epf=1000;ld eps_g;
	ld eg0=1;ld egf=0.05;ld eg;
	
	ld mu=0.5;ld alpha=0.01;
	int n_b=32;
	ld tau=0.01;

	EV del_z=0*z;
	i=-1;
	vd Jr((epf/100)+1,0);
	Eigen::Index idxmax;
	EM xk_b(4,n_b),rk_b(1,n_b),xkp1_b(4,n_b);
	vi i_uk_b(n_b),islast_b(n_b);
	for(int ep=0;ep<epf;ep++){
		/*if(ep%20==0){
			zB=z;
			del_z=0*z;
		}*/
		//dbg("ep:",ep);
		EV xk=0.1*EV::Random(4);EV xkp1;EV u(1);
		eg=eg0+ep*(egf-eg0)/(ld)epf;
		for(int it=0;it<itmax;it++){
			zB=(1-tau)*zB+tau*z;
			//dbg("it:",it);
			i++;if(i==RBsize) i=0;
			eps_g=static_cast<double>(std::rand())/RAND_MAX;
			if(eps_g<eg){
				i_uk_V[i]=rand()%5;
				u<<u_actions[i_uk_V[i]];
			}else{
				ld maxVal=QN(xk,z).col(0).maxCoeff(&idxmax);
				int ij=static_cast<int>(idxmax);
				i_uk_V[i]=ij;
				u<<u_actions[ij];
			}
			//dbg("u",u);
			get_next_states(xkp1,f,xk,u);
			xkp1_V.col(i)=xkp1;
			xk_V.col(i)=xk;
			rk_V(0,i)=rwrd(xkp1,xk,u);
			islast_V[i]=0;
			xk=xkp1;
			//dbg("xk",xk);
			if(((xk.array()<xkmin.array())||(xk.array()>xkmax.array())).any()){
				rk_V(0,i)=-1+rk_V(0,i)*(1-powl((ld)gamm,(ld)(itmax-1-it)))/(1-gamm);//CARE
				//rk_V(0,i)=10*rk_V(0,i)-1;
				islast_V[i]=1;
				break;
			}
			if(it==itmax-1){
				islast_V[i]=1;
				break;
			}
			for(int inb=0;inb<n_b;inb++){
				int ix_b=(std::rand())%RBsize;
				xk_b.col(inb)=xk_V.col(ix_b);
				rk_b(0,inb)=rk_V(0,ix_b);
				xkp1_b.col(inb)=xkp1_V.col(ix_b);
				i_uk_b[inb]=i_uk_V[ix_b];
				islast_b[inb]=islast_V[ix_b];
			}
			JdJ(J,dJ,xk_b,i_uk_b,rk_b,xkp1_b,islast_b,zB,z);
			/*if(ep>50&&it>20){
				ld Jt;
				Jc(Jt,xk_b,i_uk_b,rk_b,xkp1_b,islast_b,zB,z);
				//Finite Difference Check
				EV dJ_fd=EV::Zero(dJ.size());
				for(int i=0;i<dJ.size();i++){
					EV z1=z;z1(i)+=1e-6;
					ld J1;Jc(J1,xk_b,i_uk_b,rk_b,xkp1_b,islast_b,zB,z1);
					dJ_fd(i)=(J1-Jt)/1e-6;
				}
				if((dJ-dJ_fd).norm()<1e-4){
					dbg("Gradient check passed!");	
				} else {
					dbg("Gradient check failed!");
					dbg("Difference:",(dJ-dJ_fd).norm());
					dbg("Max Coeff:",(dJ-dJ_fd).cwiseAbs().maxCoeff());
				}
			}*/
			
			ld max_norm=10.0;
			ld grad_norm=dJ.norm();
			if(grad_norm>max_norm){
				dJ=(max_norm/grad_norm)*dJ;
			}
			//dbg("xk",xk);
			//JdJ(J,dJ,xk_V,i_uk_V,rk_V,xkp1_V,islast_V,zB,z);
			//dbg("JdJ",J);
			del_z=mu*del_z-alpha*(1-mu)*dJ;
			z+=del_z;//-0.0000000001*z
		}
		if(ep%100==0){
			Jc(Jr[int(ep/100)],xk_V,i_uk_V,rk_V,xkp1_V,islast_V,zB,z);
			dbg(ep,": ",Jr[int(ep/100)]);
			dbg("Gradient:",dJ.norm());
    		dbg("Reward mean:",rk_V.mean());
			dbg("Reward max:",rk_V.maxCoeff());
			dbg("Reward min:",rk_V.minCoeff());
			dbg("z norm:",z.norm());
			dbg("zB norm:",zB.norm());
			dbg("eg",eg);
		}
	}
	double random_value=static_cast<double>(std::rand())/RAND_MAX;
	dbg("Random value:",random_value);
	random_value=static_cast<double>(std::rand())/RAND_MAX;
	dbg("Random value:",random_value);
	random_value=static_cast<double>(std::rand())/RAND_MAX;
	dbg("Random value:",random_value);
	std::ofstream file("z.txt");
	if(file.is_open()){
		file<<z.transpose()<<std::endl;
		file<<xk_V<<std::endl;
        /*for(int i=0;i<z.size();++i){
            file<<z(i)<<std::endl;
        }*/
        file.close();
        std::cout<<"Vector written to z.txt successfully!"<<std::endl;
    }else{
		std::cerr<<"Could not open the file!"<<std::endl;
    }


	//JdJ(J,dJ,xk_V,i_uk_V,rk_V,xkp1_V,islast_V,zB,z);
	return 0;
}

void test_finite_difference(){
	EV x0(4),x1;x0<<1,3.14,2,3;
	//dbg(x0);
	EV u(1);
	//dbg("A");
	EV z=EV::Random(nz);
	EV zB=z;
	EV dJ;
	ld J;
	int RBsize=30;
	EM xk_V(4,RBsize),rk_V(1,RBsize),xkp1_V(4,RBsize);
	vi i_uk_V(RBsize),islast_V(RBsize);
	//dbg("B");
	for(int i=0;i<RBsize;i++){
		//dbg("C",i);
		i_uk_V[i]=rand()%5;
		u<<u_actions[i_uk_V[i]];get_next_states(x1,f,x0,u);dbg(x1);
		xk_V.col(i)=x0;
		rk_V(0,i)=rwrd(x1,x0,u);
		xkp1_V.col(i)=x1;
		islast_V[i]=rand()%2;
		x0=x1;
	}
	//dbg("D");
	JdJ(J,dJ,xk_V,i_uk_V,rk_V,xkp1_V,islast_V,zB,z);
	dbg("JdJ,J:",J);
	Jc(J,xk_V,i_uk_V,rk_V,xkp1_V,islast_V,zB,z);
	//Finite Difference Check
	EV dJ_fd=EV::Zero(dJ.size());
	for(int i=0;i<dJ.size();i++){
		EV z1=z;z1(i)+=1e-6;
		ld J1;Jc(J1,xk_V,i_uk_V,rk_V,xkp1_V,islast_V,zB,z1);
		dJ_fd(i)=(J1-J)/1e-6;
	}
	dbg("dJ_fd:",dJ_fd);
	dbg("dJ:",dJ);
	dbg("E");
	// Check if dJ_fd is close to dJ
	if((dJ-dJ_fd).norm()<1e-4){
		dbg("Gradient check passed!");	
	} else {
		dbg("Gradient check failed!");
		dbg("Difference:",(dJ-dJ_fd).norm());
		dbg("Max Coeff:",(dJ-dJ_fd).cwiseAbs().maxCoeff());
	}
	//dbg("F");
	//Jc(ld& J,const EM&xk,const vi&i_uk,const EM&rk,const EM&xkp1,const vi&islast, EV&zB, EV&z){
}